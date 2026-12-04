"""
Closed-loop forward replay of a real day with a per-inverter model and a running cost.

usage (from the coverage/ directory of the tree under test):
    python3 ../tools/fleet_basket/replay_run.py DEBUG_YAML PREDBAT_LOG UNTIL OUT.json [name=value ...]

This is the forward replay of tests/replay_forward.py (see "Replaying a log forwards" in docs/developing.md) with two additions:
every simulated gap also moves each inverter by what it can really deliver (inverter_model.py), recording what the plan asked
for and the inverters could not do, and the fleet curves are derived from the model's own per-inverter states of charge, as the
live system derives them from the inverters' real ones. The replay itself sets every inverter's state of charge to the fleet
total at each re-plan, which would hide the unevenness the curves exist for. name=value pairs are passed on as overrides, for
example fleet_power_curves_enable=True. replay.py runs it for several days and variants. See README.md.
"""

import atexit
import json
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "..", "apps", "predbat"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import prediction as prediction_module  # noqa: E402
import tests.replay_forward as rf  # noqa: E402
from const import PREDICT_STEP  # noqa: E402
from inverter_model import fit_total, getv, move_soc, setv  # noqa: E402
from prediction import Prediction  # noqa: E402

yaml_file, log_file, until, out = sys.argv[1:5]
overrides = sys.argv[5:]
record = []
fleet_state = {}


def physical(my_predbat, soc_kw, soc_new, minutes, forced=False):
    """
    Move each inverter by the aggregate change the plan asked for, limited by what each can deliver.
    Returns (the fleet's new SoC, the energy the plan asked for but the inverters could not deliver in kWh)
    """
    inverters = getattr(my_predbat, "inverters", None) or []
    if len(inverters) < 2:
        return soc_new, 0.0
    if "soc" not in fleet_state:
        fleet_state["soc"] = [getv(i, "soc_kw") for i in inverters]
    soc = fleet_state["soc"]
    if abs(sum(soc) - soc_kw) > 0.05:
        soc = fit_total(soc, [getv(i, "soc_max") for i in inverters], [getv(i, "reserve") for i in inverters], soc_kw)
    soc, short = move_soc(
        soc_new - soc_kw,
        soc,
        [getv(i, "soc_max") for i in inverters],
        [getv(i, "reserve") for i in inverters],
        [getv(i, "battery_rate_max_charge") for i in inverters],
        [getv(i, "battery_rate_max_discharge") for i in inverters],
        minutes,
        my_predbat.battery_loss,
        my_predbat.battery_loss_discharge,
        forced,
    )
    fleet_state["soc"] = soc
    # The next re-plan derives the fleet curves from the inverters' own states of charge, so bring them up to date as the live system would
    for inverter, value in zip(inverters, soc):
        setv(inverter, "soc_kw", value)
    return sum(soc), short


def simulate_soc(my_predbat, soc_kw, minutes, pv_kwh, load_kwh):
    """rf.simulate_soc that also records the grid energy and cost of the gap and the per-inverter shortfall"""
    if minutes <= 0:
        return soc_kw
    pv_step = dict(my_predbat.pv_forecast_minute_step)
    load_step = dict(my_predbat.load_minutes_step)
    steps = max(minutes // PREDICT_STEP, 1)
    for index in range(steps):
        pv_step[index * PREDICT_STEP] = pv_kwh / steps
        load_step[index * PREDICT_STEP] = load_kwh / steps
    pv_step.setdefault(steps * PREDICT_STEP, 0.0)
    load_step.setdefault(steps * PREDICT_STEP, 0.0)
    prediction = Prediction(my_predbat, pv_step, pv_step, load_step, load_step, soc_kw=soc_kw)
    prediction.forecast_minutes = (steps + 1) * PREDICT_STEP
    prediction.run_prediction(my_predbat.charge_limit_best, my_predbat.charge_window_best, my_predbat.export_window_best, my_predbat.export_limits_best, False, end_record=prediction.forecast_minutes, save="replay")
    soc = prediction.predict_soc.get(steps * PREDICT_STEP, soc_kw)
    states = prediction.predict_state
    state = states[sorted(states)[0]] if states else ""
    battery_state = state.split("b", 1)[1] if "b" in state else ""
    forced = battery_state in ("f+", "f-", "f/", "e-")
    soc, short = physical(my_predbat, soc_kw, soc, minutes, forced)
    dsoc = soc - soc_kw
    battery_ac = dsoc / my_predbat.battery_loss if dsoc > 0 else dsoc * my_predbat.battery_loss_discharge
    net = load_kwh - pv_kwh + battery_ac
    imp = max(net, 0.0)
    exp = max(-net, 0.0)
    now = my_predbat.minutes_now
    rate_i = my_predbat.rate_import.get(now, 0.0)
    rate_e = my_predbat.rate_export.get(now, 0.0)
    record.append(
        {
            "now": now,
            "soc": soc,
            "imp": imp,
            "exp": exp,
            "cost": imp * rate_i - exp * rate_e,
            "gap": minutes,
            "load": load_kwh,
            "pv": pv_kwh,
            "short": short,
            "forced": forced,
            "bstate": battery_state,
            "per": list(fleet_state.get("soc", [])),
        }
    )
    return soc


rf.simulate_soc = simulate_soc
original_derive = prediction_module.derive_fleet_power_curves


def derive_from_model(inverters, soc_total, *args, **kwargs):
    """Derive the fleet curves from the model's own per-inverter states of charge"""
    states = fleet_state.get("soc")
    if states and len(states) == len(inverters):
        inverters = [
            {
                "soc_kw": value,
                "soc_max": getv(inverter, "soc_max"),
                "reserve": getv(inverter, "reserve"),
                "battery_rate_max_charge": getv(inverter, "battery_rate_max_charge"),
                "battery_rate_max_discharge": getv(inverter, "battery_rate_max_discharge"),
            }
            for inverter, value in zip(inverters, states)
        ]
    return original_derive(inverters, soc_total, *args, **kwargs)


prediction_module.derive_fleet_power_curves = derive_from_model


def save_record():
    """Write the per-gap record when the replay ends"""
    with open(out, "w") as handle:
        json.dump(record, handle)


atexit.register(save_record)
argv = ["unit_test.py", "--debug_file", yaml_file, "--replay_log", log_file, "--replay_until", until, "--replay_simulate"]
for item in overrides:
    argv += ["--override", item]
sys.argv = argv
runpy.run_path(os.path.join("..", "apps", "predbat", "unit_test.py"), run_name="__main__")
