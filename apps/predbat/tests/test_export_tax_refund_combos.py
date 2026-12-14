# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
# fmt off
# pylint: disable=consider-using-f-string
# pylint: disable=line-too-long
# pylint: disable=attribute-defined-outside-init
"""Export tax refund (#6735) alongside other Predbat features.

Every combination of the factors below runs a Dutch-style 48 hour day with fixed windows (night grid charge, PV, house load,
evening export) through the Python engine with the refund off and on, and through the C++ kernel, and checks the refund's
rules hold whatever else is switched on. The quick test covers every pair of factor values (so it runs in PR CI and
run_pre_commit); the slow test runs every combination (./run_all, and nightly on main). Edge cases and a planner smoke test
follow.
"""

import contextlib
import io
import itertools
from datetime import timedelta

from const import PV_SCENARIO_NOMINAL, TIME_FORMAT
from prediction import Prediction
from prediction_kernel import create_kernel_context, run_prediction_kernel
from tests.test_infra import reset_inverter
from const import EXPORT_MODE_TARGET
from utils import dp2, pack_export_limit

STEP = 5
RATE = 10.65
TOL = 1e-6

# Factor -> values. The first value of each is the plain setting.
FACTORS = {
    "low_power_charge": [False, True],
    "low_power_export": [False, True],
    "ev": ["none", "in_charge_window", "in_export_window"],
    "car_in_load": [True, False],
    "car_from_battery": [False, True],
    "iboost": ["off", "solar", "on_export"],
    "hybrid": [False, True],
    "export_budget": [0, 2],
    "seed": [None, 0.6],
}


def check(failures, condition, message):
    """Record a failure message when condition is false"""
    if not condition:
        failures.append(message)


def pairwise(factors):
    """A deterministic set of combinations that covers every pair of values of every two factors"""
    names = list(factors)
    uncovered = set()
    for a, b in itertools.combinations(range(len(names)), 2):
        for va in range(len(factors[names[a]])):
            for vb in range(len(factors[names[b]])):
                uncovered.add((a, va, b, vb))
    rows = []
    while uncovered:
        # Start from the first uncovered pair, then fill each other factor with the value covering most uncovered pairs
        a, va, b, vb = min(uncovered)
        row = [None] * len(names)
        row[a], row[b] = va, vb
        for f in range(len(names)):
            if row[f] is not None:
                continue
            best, best_count = 0, -1
            for v in range(len(factors[names[f]])):
                count = sum(1 for g in range(len(names)) if row[g] is not None and ((min(f, g), v if f < g else row[g], max(f, g), row[g] if f < g else v) in uncovered))
                if count > best_count:
                    best, best_count = v, count
            row[f] = best
        for x, y in itertools.combinations(range(len(names)), 2):
            uncovered.discard((x, row[x], y, row[y]))
        rows.append({names[f]: factors[names[f]][row[f]] for f in range(len(names))})
    return rows


def every_combination(factors):
    """Every combination of the factor values"""
    names = list(factors)
    return [dict(zip(names, values)) for values in itertools.product(*(factors[n] for n in names))]


def setup_day(my_predbat, combo, refund, tweak=None):
    """A Dutch-style 48h day with fixed windows and the combination's settings, returns the run arguments.

    tweak(my_predbat, args) can change the settings or return replacement run arguments for an edge case.
    """
    reset_inverter(my_predbat)
    my_predbat.minutes_now = 0
    my_predbat.forecast_minutes = 48 * 60
    my_predbat.soc_max = 10.0
    my_predbat.soc_kw = 3.0
    my_predbat.reserve = 0.5
    my_predbat.best_soc_min = 0.0
    my_predbat.best_soc_keep = 0.0
    my_predbat.inverter_loss = 0.96
    my_predbat.battery_loss = 0.97
    my_predbat.battery_loss_discharge = 0.97
    my_predbat.inverter_limit = 6.0 / 60.0
    my_predbat.export_limit = 6.0 / 60.0
    for attr in ("battery_rate_max_charge", "battery_rate_max_discharge", "battery_rate_max_export", "battery_rate_max_charge_dc", "charge_rate_now", "discharge_rate_now"):
        setattr(my_predbat, attr, 5.0 / 60.0)
    my_predbat.battery_rate_max_scaling = 1.0
    my_predbat.battery_rate_max_scaling_discharge = 1.0
    my_predbat.battery_rate_min = 0.0
    my_predbat.battery_charge_power_curve = {}
    my_predbat.battery_discharge_power_curve = {}
    my_predbat.inverter_hybrid = combo["hybrid"]
    my_predbat.inverter_can_charge_during_export = True
    my_predbat.set_charge_window = True
    my_predbat.set_export_window = True
    my_predbat.set_charge_freeze = False
    my_predbat.set_export_freeze = False
    my_predbat.set_reserve_enable = False
    my_predbat.set_discharge_during_charge = True
    my_predbat.set_charge_low_power = combo["low_power_charge"]
    my_predbat.set_export_low_power = combo["low_power_export"]
    my_predbat.carbon_enable = False
    # Rates: cheap night, pricier evening; export at spot, import with the 2027 tax
    spot = [8, 7, 7, 7, 8, 9, 13, 16, 15, 12, 10, 9, 8, 7, 8, 11, 18, 24, 26, 25, 21, 16, 12, 10]
    for minute in range(my_predbat.forecast_minutes + STEP):
        price = spot[(minute // 60) % 24]
        my_predbat.rate_import[minute] = round((price + 2.0) * 1.21 + RATE, 2)
        my_predbat.rate_export[minute] = float(price)
    # EV: one car, charging in the night charge window or across the evening export
    my_predbat.num_cars = 0 if combo["ev"] == "none" else 1
    my_predbat.car_energy_reported_load = combo["car_in_load"]
    my_predbat.car_charging_from_battery = combo["car_from_battery"]
    my_predbat.car_charging_loss = 0.92
    if my_predbat.num_cars:
        start = 2 * 60 if combo["ev"] == "in_charge_window" else 18 * 60
        my_predbat.car_charging_soc[0] = 10.0
        my_predbat.car_charging_limit[0] = 60.0
        my_predbat.car_charging_slots[0] = [{"start": start, "end": start + 120, "kwh": 6.0, "average": my_predbat.rate_import[start], "octopus": False}]
    # iBoost: diverts solar surplus, outside export windows ("solar") or during them too ("on_export")
    my_predbat.iboost_enable = combo["iboost"] != "off"
    if my_predbat.iboost_enable:
        my_predbat.iboost_solar = True
        my_predbat.iboost_solar_excess = True
        my_predbat.iboost_on_export = combo["iboost"] == "on_export"
        my_predbat.iboost_charging = False
        my_predbat.iboost_gas = False
        my_predbat.iboost_gas_export = False
        my_predbat.iboost_prevent_discharge = False
        my_predbat.iboost_max_energy = 5.0
        my_predbat.iboost_max_power = 2.0 / 60.0
        my_predbat.iboost_min_power = 0.0
        my_predbat.iboost_min_soc = 0
        my_predbat.iboost_rate_threshold = 9999
        my_predbat.iboost_rate_threshold_export = 9999
        my_predbat.iboost_today = 0.0
        my_predbat.iboost_plan = []
    my_predbat.export_budget_mode = combo["export_budget"]
    my_predbat.export_budget_cap_kwh = 0.0
    my_predbat.export_budget_seed = (2.0, 0.5) if combo["export_budget"] else None
    my_predbat.metric_battery_export_tax_refund = refund
    my_predbat.export_tax_refund_seed = combo["seed"]
    pv = [0.0] * 8 + [0.3, 0.8, 1.2, 1.5, 1.5, 1.2, 0.8, 0.3] + [0.0] * 8
    load = [0.4] * 7 + [1.0, 1.0] + [0.4] * 8 + [1.2] * 5 + [0.4] * 2
    pv_step = {m: pv[(m // 60) % 24] * STEP / 60.0 for m in range(0, my_predbat.forecast_minutes, STEP)}
    load_step = {m: load[(m // 60) % 24] * STEP / 60.0 for m in range(0, my_predbat.forecast_minutes, STEP)}
    charge_window = [{"start": 2 * 60, "end": 5 * 60, "average": my_predbat.rate_import[120]}, {"start": 26 * 60, "end": 29 * 60, "average": my_predbat.rate_import[120]}]
    charge_limit = [10.0, 10.0]
    # Exports run into the evening peak; the first day's starts mid-afternoon so iBoost on export can meet PV in it. Each
    # window carries a 50% export power, which only takes effect with low-power export on
    export_window = [{"start": 15 * 60, "end": 20 * 60, "average": 26.0}, {"start": 42 * 60, "end": 44 * 60, "average": 26.0}]
    export_limits = [pack_export_limit(EXPORT_MODE_TARGET, 0, 0.5) for _ in export_window]
    args = (pv_step, load_step, charge_limit, charge_window, export_window, export_limits)
    if tweak:
        args = tweak(my_predbat, args) or args
    return args


def run_engine(my_predbat, combo, refund, save, export_floor=True, tweak=None, end_record=None):
    """One Python engine run of the combination's day, returns (result, prediction, args)"""
    args = setup_day(my_predbat, combo, refund, tweak)
    pv_step, load_step, charge_limit, charge_window, export_window, export_limits = args
    my_predbat.prediction_kernel_enable = False
    prediction = Prediction(my_predbat, pv_step, pv_step, load_step, load_step, pv_step, load_step)
    end = my_predbat.forecast_minutes if end_record is None else end_record
    result = prediction.run_prediction(charge_limit, charge_window, export_window, export_limits, PV_SCENARIO_NOMINAL, end, save=save, cache=False, export_floor=export_floor)
    return result, prediction, args


def check_combination(my_predbat, combo, tweak=None, label=None):
    """Run one combination and check the refund's rules, returns a list of failures"""
    failures = []
    label = label or ", ".join("{}={}".format(k, v) for k, v in combo.items())
    off, _, _ = run_engine(my_predbat, combo, 0.0, "best", tweak=tweak)
    on, pred, args = run_engine(my_predbat, combo, RATE, "best", tweak=tweak)
    _pv_step, _load_step, _charge_limit, charge_window, _export_window, _export_limits = args
    planned = pred.export_tax_refund_planned_kwh

    # Accounting only: the refund changes no flows, and the cost by exactly rate x refunded kWh (the low-power final run included)
    check(failures, off[1:] == on[1:], "{}: the refund changed the flows {} -> {}".format(label, off[1:6], on[1:6]))
    # The planned refund is stored to 4 decimal places, so allow rate x half of 0.0001 kWh
    check(failures, abs((off[0] - on[0]) - RATE * planned) <= RATE * 0.5e-4 + TOL, "{}: cost difference {} is not rate x refund {}".format(label, off[0] - on[0], RATE * planned))
    check(failures, planned <= on[3] + 1e-6, "{}: refunded {} kWh above the total export {}".format(label, planned, on[3]))

    windows = [(w["start"], w["end"]) for w in charge_window]
    prev_grid = my_predbat.soc_kw * (combo["seed"] or 0.0) if my_predbat.soc_max > 0 else 0.0
    total = 0.0
    for minute in range(0, my_predbat.forecast_minutes, STEP):
        if minute not in pred.predict_export_tax_refund:
            continue
        grid, pv, refund_kwh = pred.predict_export_tax_refund[minute]
        total += refund_kwh
        stamp = (my_predbat.midnight_utc + timedelta(minutes=minute)).strftime(TIME_FORMAT)
        exported = max(-pred.predict_grid_power.get(stamp, 0.0), 0.0) * STEP / 60.0
        battery_kw = pred.predict_battery_power.get(stamp, 0.0)
        soc_after = pred.predict_soc.get(minute + STEP)
        check(failures, grid >= -TOL and pv >= -TOL, "{}: {} negative part grid {} pv {}".format(label, minute, grid, pv))
        if soc_after is not None:
            check(failures, abs(grid + pv - soc_after) <= 2e-3, "{}: {} parts {} + {} != soc {}".format(label, minute, grid, pv, soc_after))
        check(failures, refund_kwh <= exported + 1e-3, "{}: {} refund {} above the export {}".format(label, minute, refund_kwh, exported))
        check(failures, refund_kwh <= TOL or battery_kw > 0, "{}: {} refund {} while the battery was not discharging ({} kW)".format(label, minute, refund_kwh, battery_kw))
        if grid > prev_grid + 1e-4:
            check(failures, any(start <= minute < end for start, end in windows), "{}: {} grid part rose {} -> {} outside a charge window".format(label, minute, prev_grid, grid))
        prev_grid = grid
    check(failures, abs(total - planned) <= 1e-3, "{}: per-step refunds {} do not add up to the planned {}".format(label, total, planned))

    # The kernel agrees with the Python engine on the same state (both without the final-plan low-power overlay or the
    # pv10 export floor, as the kernel parity test runs them)
    python_plain, pred_plain, args_plain = run_engine(my_predbat, combo, RATE, None, export_floor=False, tweak=tweak)
    pv_step, load_step, charge_limit, charge_window, export_window, export_limits = args_plain
    pred_plain.kernel_handle = create_kernel_context(pred_plain)
    kernel = run_prediction_kernel(pred_plain, charge_limit, charge_window, export_window, export_limits, PV_SCENARIO_NOMINAL, my_predbat.forecast_minutes, 5, False) if pred_plain.kernel_handle else None
    check(failures, kernel is not None, "{}: the kernel did not run".format(label))
    if kernel is not None:
        check(failures, all(abs(a - b) < 1e-6 for a, b in zip(kernel[:6], python_plain[:6])), "{}: kernel {} differs from Python {}".format(label, kernel[:6], python_plain[:6]))

    # The sensor reports the plan's refund
    my_predbat.predict_export_tax_refund = pred.predict_export_tax_refund
    my_predbat.export_tax_refund_planned_kwh = planned
    my_predbat.publish_export_tax_refund()
    item = my_predbat.dashboard_values.get(my_predbat.prefix + ".export_tax_refund", {})
    check(failures, item.get("state") == dp2(planned), "{}: sensor state {} expected {}".format(label, item.get("state"), dp2(planned)))
    my_predbat.last_check_prediction = pred
    return failures


def run_combinations(my_predbat, combos, title):
    """Check every combination, print failures, returns True on failure"""
    print("**** Export tax refund combinations: {} ({} combinations) ****".format(title, len(combos)))
    from tests.test_kernel_parity import snapshot_scenario_state, restore_scenario_state

    state = snapshot_scenario_state(my_predbat)
    saved = {attr: getattr(my_predbat, attr, None) for attr in ("metric_battery_export_tax_refund", "export_tax_refund_seed", "export_tax_refund_planned_kwh", "predict_export_tax_refund", "export_tax_refund_settlement_minutes")}
    failed = False
    refunded = []
    try:
        my_predbat.export_tax_refund_settlement_minutes = 15
        for combo in combos:
            with contextlib.redirect_stdout(io.StringIO()):
                failures = check_combination(my_predbat, combo)
            refunded.append(my_predbat.export_tax_refund_planned_kwh)
            for failure in failures[:5]:
                print("ERROR: export tax refund combination: " + failure)
            failed |= bool(failures)
    finally:
        for attr, value in saved.items():
            setattr(my_predbat, attr, value)
        my_predbat.dashboard_values.pop(my_predbat.prefix + ".export_tax_refund", None)
        restore_scenario_state(my_predbat, state)
    # Guard against a scenario that never exports grid energy, which would pass every check while testing nothing
    if not any(kwh > 0.5 for kwh in refunded):
        print("ERROR: export tax refund combinations refunded nothing - the scenario no longer exercises the refund")
        failed = True
    return failed


def run_export_tax_refund_pairwise_tests(my_predbat):
    """Quick: every pair of factor values (low power, EV, iBoost, hybrid, export budget, seed)"""
    return run_combinations(my_predbat, pairwise(FACTORS), "pairwise")


def run_export_tax_refund_full_combination_tests(my_predbat):
    """Slow: every combination of the factor values"""
    return run_combinations(my_predbat, every_combination(FACTORS), "every combination")


PLAIN = {name: values[0] for name, values in FACTORS.items()}


def edge_no_export(my_predbat, args):
    """No export windows"""
    pv_step, load_step, charge_limit, charge_window, _export_window, _export_limits = args
    return pv_step, load_step, charge_limit, charge_window, [], []


def edge_negative_export(my_predbat, args):
    """Export prices below zero all day"""
    for minute in my_predbat.rate_export:
        my_predbat.rate_export[minute] = -3.0
    return args


def edge_full_start(my_predbat, args):
    """Battery full at the start, no grid charge"""
    my_predbat.soc_kw = my_predbat.soc_max
    pv_step, load_step, _charge_limit, _charge_window, export_window, export_limits = args
    return pv_step, load_step, [], [], export_window, export_limits


def edge_reserve_start(my_predbat, args):
    """Battery at its reserve at the start"""
    my_predbat.soc_kw = my_predbat.reserve
    return args


def edge_export_limited(my_predbat, args):
    """A 1 kW export limit and a 2 kW inverter limit cut the export"""
    my_predbat.export_limit = 1.0 / 60.0
    my_predbat.inverter_limit = 2.0 / 60.0
    return args


def edge_zero_battery(my_predbat, args):
    """No battery capacity"""
    my_predbat.soc_max = 0.0
    my_predbat.soc_kw = 0.0
    my_predbat.reserve = 0.0
    pv_step, load_step, _charge_limit, charge_window, export_window, export_limits = args
    return pv_step, load_step, [0.0 for _ in charge_window], charge_window, export_window, export_limits


def edge_freeze_charge(my_predbat, args):
    """Freeze charge windows (a target equal to the reserve with set_charge_freeze): the battery holds, nothing is charged from the grid"""
    my_predbat.set_charge_freeze = True
    pv_step, load_step, _charge_limit, charge_window, export_window, export_limits = args
    return pv_step, load_step, [my_predbat.reserve for _ in charge_window], charge_window, export_window, export_limits


EDGES = [
    ("no export windows", edge_no_export, {"refund": 0.0}),
    ("negative export prices", edge_negative_export, {"refund_min": 1.0}),
    ("battery full at start, no grid charge", edge_full_start, {"grid_never_grows": True}),
    ("battery at reserve at start", edge_reserve_start, {"refund_min": 1.0}),
    ("export and inverter limits", edge_export_limited, {"refund_min": 1.0}),
    ("zero size battery", edge_zero_battery, {"refund": 0.0}),
    ("freeze charge", edge_freeze_charge, {"grid_never_grows": True}),
]


def run_export_tax_refund_edge_tests(my_predbat):
    """Quick: boundary cases for the export tax refund, each run through the same rule checks"""
    print("**** Export tax refund edge cases ****")
    from tests.test_kernel_parity import snapshot_scenario_state, restore_scenario_state

    state = snapshot_scenario_state(my_predbat)
    saved = {attr: getattr(my_predbat, attr, None) for attr in ("metric_battery_export_tax_refund", "export_tax_refund_seed", "export_tax_refund_planned_kwh", "predict_export_tax_refund", "export_tax_refund_settlement_minutes")}
    failed = False
    try:
        my_predbat.export_tax_refund_settlement_minutes = 15
        for name, tweak, expect in EDGES:
            with contextlib.redirect_stdout(io.StringIO()):
                failures = check_combination(my_predbat, PLAIN, tweak=tweak, label=name)
            pred = my_predbat.last_check_prediction
            planned = pred.export_tax_refund_planned_kwh
            if "refund" in expect:
                check(failures, abs(planned - expect["refund"]) < 1e-6, "{}: refunded {} kWh, expected {}".format(name, planned, expect["refund"]))
            if "refund_min" in expect:
                check(failures, planned >= expect["refund_min"], "{}: refunded {} kWh, expected at least {}".format(name, planned, expect["refund_min"]))
            if expect.get("grid_never_grows"):
                grids = [grid for grid, _pv, _r in pred.predict_export_tax_refund.values()]
                check(failures, all(grid <= 1e-6 for grid in grids), "{}: the grid part grew to {} kWh".format(name, max(grids) if grids else 0))
            for failure in failures[:5]:
                print("ERROR: export tax refund edge case: " + failure)
            failed |= bool(failures)

        # Steps past the end of the recorded plan don't count towards the planned refund
        with contextlib.redirect_stdout(io.StringIO()):
            _result, pred, _args = run_engine(my_predbat, PLAIN, RATE, "best", end_record=17 * 60)
        in_record = sum(r for minute, (_g, _p, r) in pred.predict_export_tax_refund.items() if minute < 17 * 60)
        beyond = sum(r for minute, (_g, _p, r) in pred.predict_export_tax_refund.items() if minute >= 17 * 60)
        if abs(pred.export_tax_refund_planned_kwh - in_record) > 1e-3 or beyond <= 0:
            print("ERROR: export tax refund edge case: end of record - planned {} kWh, refunded before the end {}, after {}".format(pred.export_tax_refund_planned_kwh, in_record, beyond))
            failed = True
    finally:
        for attr, value in saved.items():
            setattr(my_predbat, attr, value)
        my_predbat.dashboard_values.pop(my_predbat.prefix + ".export_tax_refund", None)
        restore_scenario_state(my_predbat, state)
    return failed


# Planner: full replans with the refund off and on, across features that change which windows the planner picks
PLANNER_FACTORS = {
    "export_more_solar": [False, True],
    "low_power": [False, True],
    "ev": [False, True],
    "iboost": [False, True],
}
# A small allowance for the optimiser's search variation (seen at up to 2c per 48h on real Dutch prices)
PLANNER_TOLERANCE = 3.0


def planner_scenario(ev):
    """A Dutch-style day for the scenario framework"""
    spot = [8, 7, 7, 7, 8, 9, 13, 16, 15, 12, 10, 9, 8, 7, 8, 11, 18, 24, 26, 25, 21, 16, 12, 10]
    pv = [0.0] * 8 + [0.6, 1.6, 2.4, 3.0, 3.0, 2.4, 1.6, 0.6] + [0.0] * 8
    load = [0.4] * 7 + [1.0, 1.0] + [0.4] * 8 + [1.2] * 5 + [0.4] * 2
    params = {
        "battery": {"soc_max_kwh": 10.0, "initial_soc_percent": 30.0, "rate_max_charge_kw": 5.0, "rate_max_discharge_kw": 5.0},
        "inverter": {"hybrid": False, "inverter_limit_kw": 6.0, "export_limit_kw": 6.0},
        "clock": {"minutes_now": 0},
        "load_scaling": {"nominal": 1.0, "pv10": 1.0, "pv90": 1.0},
    }
    if ev:
        params["cars"] = {"num_cars": 1, "battery_kwh": [60.0], "slots": [[{"start": 120, "end": 240, "kwh": 6.0}]]}
    return {
        "id": 0,
        "seed": 0,
        "params": params,
        "data": {
            "rate_import_day": [round((spot[m // 60] + 2.0) * 1.21 + RATE, 2) for m in range(1440)],
            "rate_export_day": [float(spot[m // 60]) for m in range(1440)],
            "load_day_kwh": [load[m // 60] / 60.0 for m in range(1440)],
            "pv_day_kw": [pv[m // 60] for m in range(1440)],
        },
    }


def planner_predbat(combo):
    """A PredBat set up for one planner combination"""
    from unit_test import create_predbat
    from tests.test_random_scenarios import RANDOM_TEMPLATE, apply_scenario_to_predbat

    plan_predbat = create_predbat()
    reset_inverter(plan_predbat)
    plan_predbat.read_debug_yaml(RANDOM_TEMPLATE)
    plan_predbat.config_root = "./"
    plan_predbat.save_restore_dir = "./"
    plan_predbat.load_user_config()
    apply_scenario_to_predbat(plan_predbat, planner_scenario(combo["ev"]))
    plan_predbat.args["threads"] = 0
    plan_predbat.debug_enable = False
    plan_predbat.set_charge_window = True
    plan_predbat.set_export_window = True
    plan_predbat.calculate_best_export = True
    plan_predbat.set_export_freeze = combo["export_more_solar"]
    plan_predbat.export_more_solar = combo["export_more_solar"]
    plan_predbat.set_charge_low_power = combo["low_power"]
    plan_predbat.set_export_low_power = combo["low_power"]
    plan_predbat.iboost_enable = combo["iboost"]
    if combo["iboost"]:
        plan_predbat.iboost_solar = True
        plan_predbat.iboost_solar_excess = True
        plan_predbat.iboost_on_export = False
        plan_predbat.iboost_max_energy = 5.0
        plan_predbat.iboost_max_power = 2.0 / 60.0
        plan_predbat.iboost_min_power = 0.0
        plan_predbat.iboost_min_soc = 0
        plan_predbat.iboost_today = 0.0
    plan_predbat.export_tax_refund_settlement_minutes = 15
    plan_predbat.export_tax_refund_seed = 0.5
    return plan_predbat


def plan_and_score(combo):
    """Plan with the refund off and on, score both plans with the refund on, returns (failures, costs)"""
    failures = []
    label = ", ".join("{}={}".format(k, v) for k, v in combo.items())
    plans = {}
    for name, refund in (("off", 0.0), ("on", RATE)):
        plan_predbat = planner_predbat(combo)
        plan_predbat.metric_battery_export_tax_refund = refund
        plan_predbat.dashboard_values.pop(plan_predbat.prefix + ".export_tax_refund", None)
        plan_predbat.plan_valid = False
        try:
            plan_predbat.calculate_plan(recompute=True)
        except Exception as error:  # pylint: disable=broad-except
            failures.append("{}: planning with the refund {} raised {}".format(label, name, error))
            return failures, {}
        plans[name] = (plan_predbat.charge_limit_best, plan_predbat.charge_window_best, plan_predbat.export_window_best, plan_predbat.export_limits_best)
        item = plan_predbat.dashboard_values.get(plan_predbat.prefix + ".export_tax_refund")
        if refund:
            check(failures, item is not None and item.get("state") == dp2(plan_predbat.export_tax_refund_planned_kwh), "{}: sensor {} for a planned refund of {}".format(label, item, plan_predbat.export_tax_refund_planned_kwh))
        else:
            check(failures, item is None, "{}: sensor published with the refund off".format(label))
    # Score both plans the same way, with the refund on
    scorer = planner_predbat(combo)
    scorer.metric_battery_export_tax_refund = RATE
    scorer.prediction_kernel_enable = False
    costs = {}
    for name, (charge_limit, charge_window, export_window, export_limits) in plans.items():
        pred = Prediction(scorer, scorer.pv_forecast_minute_step, scorer.pv_forecast_minute10_step, scorer.load_minutes_step, scorer.load_minutes_step10)
        costs[name] = pred.run_prediction(charge_limit, charge_window, export_window, export_limits, PV_SCENARIO_NOMINAL, scorer.end_record, save=None, cache=False)[0]
    check(failures, costs["on"] <= costs["off"] + PLANNER_TOLERANCE, "{}: the plan made with the refund costs {:.2f}, more than the plan made without it {:.2f}".format(label, costs["on"], costs["off"]))
    return failures, costs


def run_planner_combinations(combos, title):
    """Plan each combination, print failures and costs, returns True on failure"""
    print("**** Export tax refund planner: {} ({} combinations) ****".format(title, len(combos)))
    failed = False
    for combo in combos:
        with contextlib.redirect_stdout(io.StringIO()):
            failures, costs = plan_and_score(combo)
        print("  {} -> cost with refund: plan made without {}, with {}".format(combo, *(dp2(costs.get(n, 0)) for n in ("off", "on"))))
        for failure in failures[:5]:
            print("ERROR: export tax refund planner: " + failure)
        failed |= bool(failures)
    return failed


def run_export_tax_refund_planner_smoke_tests(my_predbat):
    """Quick: the planner with the refund on, with every planner factor off and then on"""
    names = list(PLANNER_FACTORS)
    return run_planner_combinations([{n: False for n in names}, {n: True for n in names}], "smoke")


def run_export_tax_refund_planner_combination_tests(my_predbat):
    """Slow: the planner with the refund on, every combination of export more solar, low power, EV and iBoost"""
    return run_planner_combinations(every_combination(PLANNER_FACTORS), "every combination")
