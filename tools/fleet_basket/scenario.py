"""
Plan one synthetic fleet scenario and score it.

usage (from the coverage/ directory of the tree under test):
    python3 ../tools/fleet_basket/scenario.py DUMP TARIFF SEASON FLEET START on|off OUT.json

DUMP is a predbat_debug yaml. Its plan inputs (load, PV, battery settings) are kept and its inverters, rates and, for summer,
its PV are replaced by the scenario. "on" turns fleet_power_curves_enable on, "off" leaves it off. The plan is then replayed
through the per-inverter model in inverter_model.py and the result written as JSON. See README.md.
"""

import copy
import json
import math
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "..", "apps", "predbat"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tests.test_single_debug as tsd  # noqa: E402
from const import PREDICT_STEP  # noqa: E402
from inverter_model import fit_total, move_soc, setv  # noqa: E402
from prediction import Prediction  # noqa: E402
from rates import TARIFFS  # noqa: E402

# fleet name -> list of (capacity kWh, rate kW), or None to keep the dump's own inverters
FLEETS = {
    "home": None,
    "pair": [(9.5, 2.6), (9.5, 2.6)],
    "mixed": [(9.5, 2.6), (5.2, 2.6)],
    "big": [(13.5, 5.0), (19.0, 5.0)],
}
# start name -> state of charge of each inverter as a fraction of its capacity, in turn
STARTS = {"balanced": [0.6], "uneven": [0.95, 0.95, 0.25]}
RESERVE_PERCENT = 4


def apply_fleet(p, fleet, start):
    """Rebuild the inverters and the fleet totals from the fleet and start names"""
    spec = FLEETS[fleet]
    fracs = STARTS[start]
    invs = p.inverters
    if spec is None:
        spec = [(i.soc_max, i.battery_rate_max_charge * 60.0) for i in invs]
    else:
        # copies, so the dump's own objects are not shared
        invs = [copy.copy(invs[min(n, len(invs) - 1)]) for n in range(len(spec))]
    total_soc = total_cap = total_res = total_rate = 0.0
    for n, (inv, (cap, rate)) in enumerate(zip(invs, spec)):
        frac = fracs[n % len(fracs)]
        soc = cap * frac
        res = cap * RESERVE_PERCENT / 100.0
        r = rate / 60.0
        values = (
            ("soc_max", cap),
            ("soc_kw", soc),
            ("reserve", res),
            ("battery_rate_max_charge", r),
            ("battery_rate_max_charge_dc", r),
            ("battery_rate_max_discharge", r),
            ("battery_rate_max_export", r),
            ("soc_percent", round(100 * frac)),
            ("reserve_percent", RESERVE_PERCENT),
            ("reserve_current", res),
            ("reserve_percent_current", RESERVE_PERCENT),
        )
        for name, value in values:
            if isinstance(inv, dict) or hasattr(inv, name):
                setv(inv, name, value)
        total_soc += soc
        total_cap += cap
        total_res += res
        total_rate += r
    p.inverters = invs
    p.num_inverters = len(invs)
    p.soc_kw = round(total_soc, 3)
    p.soc_max = round(total_cap, 3)
    p.reserve = round(total_res, 3)
    p.reserve_current = round(total_res, 3)
    p.reserve_percent = RESERVE_PERCENT
    p.reserve_current_percent = RESERVE_PERCENT
    p.soc_percent = round(100 * total_soc / total_cap)
    p.battery_rate_max_charge = p.battery_rate_max_charge_dc = p.battery_rate_max_discharge = p.battery_rate_max_export = total_rate
    p.inverter_limit = total_rate
    p.charge_rate_now = p.discharge_rate_now = total_rate
    p.current_charge_limit = 100
    p.current_charge_limit_kwh = p.soc_max


def apply_rates(p, tariff):
    """Replace the import and export rates with a tariff pair's half-hourly shape"""
    imp, exp = TARIFFS[tariff]
    for name, shape in (("rate_import", imp), ("rate_export", exp)):
        for target in (getattr(p, name), getattr(p, name + "_base", None)):
            if isinstance(target, dict):
                for k in list(target):
                    target[k] = shape[(k % 1440) // 30]
    for name in ("rate_import_no_io", "rate_import_pre_saving", "rate_export_pre_saving"):
        target = getattr(p, name, None)
        if isinstance(target, dict):
            shape = exp if "export" in name else imp
            for k in list(target):
                target[k] = shape[(k % 1440) // 30]


def apply_season(p, season):
    """Summer: a long PV day and half the load. Winter keeps the dump's own"""
    if season != "summer":
        return
    for name, scale in (("pv_forecast_minute", 1.0), ("pv_forecast_minute10", 0.7), ("pv_forecast_minute90", 1.2)):
        d = getattr(p, name)
        for k in list(d):
            tod = k % 1440
            kw = 0.0
            if 300 <= tod <= 1260:
                kw = 5.5 * math.sin(math.pi * (tod - 300) / 960.0) ** 1.5
            d[k] = round(kw / 60.0 * scale, 5)
    p.load_scaling = p.load_scaling * 0.5
    p.load_scaling10 = p.load_scaling10 * 0.5


def score(p, prediction):
    """Replay the plan's forced actions through the per-inverter model: shortfall in kWh of forced charge and forced export"""
    invs = p.inverters
    cap = [i.soc_max for i in invs]
    res = [i.reserve for i in invs]
    rate_c = [i.battery_rate_max_charge for i in invs]
    rate_d = [i.battery_rate_max_discharge for i in invs]
    soc = [i.soc_kw for i in invs]
    states = prediction.predict_state
    socs = prediction.predict_soc
    short_charge = short_export = 0.0
    steps_charge = steps_export = 0
    export_planned = charge_planned = value_lost = 0.0
    prev = p.soc_kw
    steps = []
    for idx, key in enumerate(sorted(states)):
        minute = idx * PREDICT_STEP
        new = socs.get(minute + PREDICT_STEP)
        if minute > 24 * 60 or new is None:
            break
        want = new - prev
        prev = new
        battery_state = states[key].split("b", 1)[1] if "b" in states[key] else ""
        forced = battery_state in ("f+", "f-", "f/", "e-")
        soc, short = move_soc(want, soc, cap, res, rate_c, rate_d, PREDICT_STEP, p.battery_loss, p.battery_loss_discharge, forced)
        if forced:
            if want > 0:
                charge_planned += want
            else:
                export_planned += -want
            if short > 0.01:
                steps.append({"minute": p.minutes_now + minute, "kind": "charge" if want > 0 else "export", "planned_kwh": round(abs(want), 3), "short_kwh": round(short, 3), "inverter_soc": [round(x, 2) for x in soc]})
                if want > 0:
                    short_charge += short
                    steps_charge += 1
                else:
                    short_export += short
                    steps_export += 1
                    value_lost += short * p.battery_loss_discharge * p.rate_export.get(p.minutes_now + minute, 0.0) / 100.0
        # the plan's own state of charge is the reference, so put the model back on it when it has drifted
        if abs(sum(soc) - new) > 0.05:
            soc = fit_total(soc, cap, res, new)
    return {
        "short_charge_kwh": round(short_charge, 2),
        "short_export_kwh": round(short_export, 2),
        "steps_charge": steps_charge,
        "steps_export": steps_export,
        "forced_export_kwh": round(export_planned, 2),
        "forced_charge_kwh": round(charge_planned, 2),
        "export_income_at_risk_gbp": round(value_lost, 2),
        "short_steps": steps,
    }


def main():
    """Plan the scenario named on the command line, score the plan and write the result"""
    dump, tariff, season, fleet, start, variant, out = sys.argv[1:8]

    def run(test_name, p, debug_file, **kwargs):
        """Replacement for the debug-dump test: build the scenario, plan it and score the plan"""
        p.load_user_config()
        tsd.load_debug_dump(p, debug_file)
        p.fleet_power_curves_enable = variant == "on"
        for name, value in json.loads(os.environ.get("BASKET_SET", "{}")).items():
            setattr(p, name, value)
        p.prediction_kernel_enable = True
        p.plan_debug = False
        p.debug_enable = False
        apply_fleet(p, fleet, start)
        apply_rates(p, tariff)
        apply_season(p, season)
        tsd.rebuild_battery_value_rates(p)
        tsd.rescan_rate_windows(p, verbose=False)
        p.calculate_plan(recompute=True, debug_mode=False)
        pv = p.pv_forecast_minute_step
        load = p.load_minutes_step
        prediction = Prediction(p, pv, pv, load, load)
        prediction.run_prediction(p.charge_limit_best, p.charge_window_best, p.export_window_best, p.export_limits_best, False, end_record=p.end_record, save="best" if (p.set_charge_low_power or p.set_export_low_power) else "replay")
        result = score(p, prediction)
        result.update(
            {
                "tariff": tariff,
                "season": season,
                "fleet": fleet,
                "start": start,
                "variant": variant,
                "soc_start": p.soc_kw,
                "soc_max": p.soc_max,
                "charge_windows": len(p.charge_window_best),
                "export_windows": len(p.export_window_best),
            }
        )
        with open(out, "w") as handle:
            json.dump(result, handle)
        print("BASKET_RESULT", json.dumps(result))
        return False

    tsd.run_single_debug = run
    sys.argv = ["unit_test.py", "--debug_file", dump]
    runpy.run_path(os.path.join("..", "apps", "predbat", "unit_test.py"), run_name="__main__")


if __name__ == "__main__":
    main()
