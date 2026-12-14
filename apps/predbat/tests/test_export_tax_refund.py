# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
# fmt off
# pylint: disable=consider-using-f-string
# pylint: disable=line-too-long
# pylint: disable=attribute-defined-outside-init
"""Tests for the PV / grid ledger draw order behind the export tax refund (issue #6735)"""

import random

from const import PV_SCENARIO_NOMINAL
from prediction import Prediction
from utils import dp1
from export_budget import (
    EXPORT_BUDGET_PV_ORIGIN,
    EXPORT_BUDGET_ORDER_HOUSE_GRID_FIRST,
    EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST,
    export_budget_draw,
    export_budget_house_from_battery,
    export_budget_house_share,
    export_budget_ledger_step,
    export_budget_update,
    export_tax_refund_charge_pv_frac,
    export_tax_refund_replay,
)
from tests.test_export_budget import BUDGET_CASES, cumulative, setup_budget_case


def close(a, b, tol=1e-9):
    """True when two floats are equal within tol"""
    return abs(a - b) <= tol


def check(failed, condition, message):
    """Print a failure message when condition is false, returns the updated failed flag"""
    if not condition:
        print("ERROR: export tax refund: {}".format(message))
        return True
    return failed


def reference_pv_origin_update(pv_part, grid_part, soc_before, soc_after, charge_kwh, pv_now, house_frac, cap):
    """The pv_origin step exactly as #5538 wrote it before the draw order was split out, used to prove the refactor is bit-identical"""
    delta = soc_after - soc_before
    if delta > 0:
        pv_frac = min(charge_kwh, pv_now) / charge_kwh if charge_kwh > 0 else 0.0
        pv_part += delta * pv_frac
        grid_part += delta * (1.0 - pv_frac)
    elif delta < 0:
        removed = -delta
        removed_house = removed * house_frac
        removed_export = removed - removed_house
        from_grid = min(grid_part, removed_house)
        grid_part -= from_grid
        pv_part = max(pv_part - (removed_house - from_grid), 0.0)
        from_pv = min(pv_part, removed_export)
        pv_part -= from_pv
        grid_part = max(grid_part - (removed_export - from_pv), 0.0)
    total = pv_part + grid_part
    if total > 0:
        scale = soc_after / total
        pv_part *= scale
        grid_part *= scale
    else:
        pv_part = 0.0
        grid_part = soc_after
    if pv_part > cap:
        grid_part += pv_part - cap
        pv_part = cap
    return pv_part, grid_part


def test_pv_origin_unchanged():
    """export_budget_update in pv_origin mode gives bit-identical results to the original step"""
    failed = False
    rng = random.Random(6735)
    for case in range(5000):
        pv_part = rng.choice([0.0, rng.uniform(0, 5)])
        grid_part = rng.choice([0.0, rng.uniform(0, 5)])
        soc_before = pv_part + grid_part
        soc_after = max(soc_before + rng.uniform(-2, 2), 0.0)
        charge_kwh = rng.choice([0.0, rng.uniform(0, 2)])
        pv_now = rng.choice([0.0, rng.uniform(0, 2)])
        house_frac = rng.choice([0.0, 1.0, rng.uniform(0, 1)])
        cap = rng.choice([10.0, rng.uniform(0.5, 6)])
        expect = reference_pv_origin_update(pv_part, grid_part, soc_before, soc_after, charge_kwh, pv_now, house_frac, cap)
        _, pv, grid = export_budget_update(EXPORT_BUDGET_PV_ORIGIN, 0, pv_part, grid_part, soc_before, soc_after, charge_kwh, pv_now, house_frac, 0, cap)
        if (pv, grid) != expect:
            failed = check(failed, False, "case {} pv_origin changed: got {} {} expected {}".format(case, pv, grid, expect))
            break
    return failed


def test_draw_orders():
    """The two draw orders take house and export energy from opposite parts"""
    failed = False
    # Stored 0.5 PV + 0.5 grid, 0.3 out to the house and 0.4 out to export
    pv, grid, from_grid = export_budget_draw(EXPORT_BUDGET_ORDER_HOUSE_GRID_FIRST, 0.5, 0.5, 0.3, 0.4)
    failed = check(failed, close(pv, 0.1) and close(grid, 0.2) and close(from_grid, 0.0), "house grid first {} {} {}".format(pv, grid, from_grid))
    pv, grid, from_grid = export_budget_draw(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, 0.5, 0.5, 0.3, 0.4)
    failed = check(failed, close(pv, 0.2) and close(grid, 0.1) and close(from_grid, 0.4), "export grid first {} {} {}".format(pv, grid, from_grid))
    # Export larger than the grid part: the rest of the export comes from PV, and the refund is only on the grid part
    pv, grid, from_grid = export_budget_draw(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, 0.5, 0.5, 0.2, 0.8)
    failed = check(failed, close(pv, 0.0) and close(grid, 0.0) and close(from_grid, 0.5), "export beyond the grid part {} {} {}".format(pv, grid, from_grid))
    # House larger than the PV part: the house falls back to the grid part after export has taken its share
    pv, grid, from_grid = export_budget_draw(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, 0.2, 1.0, 0.5, 0.3)
    failed = check(failed, close(pv, 0.0) and close(grid, 0.4) and close(from_grid, 0.3), "house beyond the PV part {} {} {}".format(pv, grid, from_grid))
    return failed


def test_zonneplan_example():
    """Zonneplan's example: in one quarter-hour import 2 kWh, the house uses 1 and the battery stores 1; the stored kWh exported in the evening is refunded"""
    failed = False
    # No PV, so the whole kWh stored is grid
    pv, grid, from_grid = export_budget_ledger_step(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 10.0)
    failed = check(failed, close(pv, 0.0) and close(grid, 1.0) and close(from_grid, 0.0), "afternoon store {} {} {}".format(pv, grid, from_grid))
    # The evening export carries the grid kWh over between quarter-hours
    pv, grid, from_grid = export_budget_ledger_step(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, pv, grid, 1.0, 0.0, 0.0, 0.0, 10.0)
    failed = check(failed, close(pv, 0.0) and close(grid, 0.0) and close(from_grid, 1.0), "evening export {} {} {}".format(pv, grid, from_grid))
    return failed


def test_mixed_evening():
    """A battery holding PV and grid energy exports the grid part first and runs the house from PV"""
    failed = False
    # 2 kWh PV + 1 kWh grid stored; 2 kWh out, half to the house, half to export
    pv, grid, from_grid = export_budget_ledger_step(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, 2.0, 1.0, 3.0, 1.0, 0.0, 0.5, 10.0)
    failed = check(failed, close(pv, 1.0) and close(grid, 0.0) and close(from_grid, 1.0), "refund order {} {} {}".format(pv, grid, from_grid))
    # The same step under pv_origin's order exports PV and the house uses the grid kWh, so nothing would be refunded
    pv, grid, from_grid = export_budget_ledger_step(EXPORT_BUDGET_ORDER_HOUSE_GRID_FIRST, 2.0, 1.0, 3.0, 1.0, 0.0, 0.5, 10.0)
    failed = check(failed, close(pv, 1.0) and close(grid, 0.0) and close(from_grid, 0.0), "pv_origin order {} {} {}".format(pv, grid, from_grid))
    # Charging splits by the PV share and the parts always sum to the SoC
    pv, grid, from_grid = export_budget_ledger_step(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, 1.0, 0.0, 1.0, 2.0, 0.25, 1.0, 10.0)
    failed = check(failed, close(pv, 1.25) and close(grid, 0.75) and close(pv + grid, 2.0) and close(from_grid, 0.0), "charge split {} {} {}".format(pv, grid, from_grid))
    return failed


def test_house_share():
    """The house share follows the draw order: the whole load for pv_origin's order, only what PV leaves for the refund order"""
    failed = False
    for battery_out, load, pv in ((0.8, 0.5, 1.0), (0.8, 0.5, 0.2), (0.3, 0.5, 0.0), (0.0, 0.5, 0.0)):
        expect = export_budget_house_from_battery(EXPORT_BUDGET_PV_ORIGIN, battery_out, load, pv)
        failed = check(failed, close(export_budget_house_share(EXPORT_BUDGET_ORDER_HOUSE_GRID_FIRST, battery_out, load, pv), expect), "house grid first share {} {} {}".format(battery_out, load, pv))
    failed = check(failed, close(export_budget_house_share(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, 0.8, 0.5, 0.2), 0.3), "refund order part load")
    failed = check(failed, close(export_budget_house_share(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, 0.8, 0.5, 1.0), 0.0), "refund order PV covers load")
    failed = check(failed, close(export_budget_house_share(EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST, 0.3, 0.5, 0.0), 0.3), "refund order capped by battery")
    return failed


def test_charge_pv_frac():
    """The charge split counts as grid only the import that covers the battery's AC charge demand"""
    failed = False
    failed = check(failed, close(export_tax_refund_charge_pv_frac(1.0, 1.0, 1.0), 0.0), "all grid")
    failed = check(failed, close(export_tax_refund_charge_pv_frac(1.0, 0.4, 1.0), 0.6), "part grid")
    failed = check(failed, close(export_tax_refund_charge_pv_frac(1.0, -0.5, 1.0), 1.0), "exporting while charging is all PV")
    failed = check(failed, close(export_tax_refund_charge_pv_frac(0.9, 1.0, 0.95), 0.0), "grid above the charge caps at all grid")
    failed = check(failed, close(export_tax_refund_charge_pv_frac(0.0, 1.0, 1.0), 0.0), "no charge")
    return failed


def test_replay():
    """The refund replay errs towards a smaller refund"""
    failed = False
    # Flow fallback: 4 kWh grid charge, 2 kWh exported from the battery, then 1 kWh PV charge -> 2 grid, 1 PV
    zero = [0.0] * 7
    share, steps = export_tax_refund_replay(cumulative([0.0] * 6 + [1.0]), cumulative([0.0] * 4 + [1.0, 1.0, 0.0]), cumulative([1.0] * 4 + [0.0] * 3), cumulative(zero), 10.0)
    failed = check(failed, steps == 7 and close(share, 2.0 / 3.0), "flow fallback {} {}".format(share, steps))
    # Zonneplan's example: import 2, house 1, battery 1 -> the stored kWh is grid; then 1 kWh of PV charge
    share, steps = export_tax_refund_replay(cumulative([0.0, 1.0]), cumulative([0.0, 0.0]), cumulative([2.0, 0.0]), cumulative([1.0, 0.0]), 10.0)
    failed = check(failed, close(share, 0.5), "house used part of the import {}".format(share))
    # Measured SoC: the 3 kWh already stored counts as PV, 2 kWh grid charge, then an unexplained 0.3 kWh drop comes off the grid part
    share, steps = export_tax_refund_replay(cumulative([0.0, 0.0]), cumulative([0.0, 0.0]), cumulative([2.0, 0.0]), cumulative([0.0, 0.0]), 10.0, soc_history={10: 3.0, 5: 5.0, 0: 4.7})
    failed = check(failed, steps == 2 and close(share, 1.7 / 4.7), "measured SoC unexplained drop {} {}".format(share, steps))
    # Measured SoC with nothing but the starting energy: all PV, so no refund on it
    share, steps = export_tax_refund_replay(cumulative([0.0]), cumulative([0.0]), cumulative([0.0]), cumulative([0.0]), 10.0, soc_history={5: 3.0, 0: 3.0})
    failed = check(failed, close(share, 0.0), "measured SoC start counts as PV {}".format(share))
    # Battery export with house load and PV: PV covers the house, so the battery's output is all export, taken from the grid part
    share, steps = export_tax_refund_replay(cumulative([0.0, 0.0, 0.5]), cumulative([0.0, 0.0, 1.0]), cumulative([1.0, 1.0, 0.0]), cumulative([0.0, 0.0, 0.5]), 10.0, soc_history={15: 0.0, 10: 1.0, 5: 2.0, 0: 1.0})
    failed = check(failed, close(share, 1.0), "export takes the grid part first {}".format(share))
    # No usable history
    share, steps = export_tax_refund_replay({}, cumulative([0.0]), cumulative([0.0]), cumulative([0.0]), 10.0)
    failed = check(failed, share is None and steps == 0, "no history {} {}".format(share, steps))
    return failed


def netting_history():
    """Three 5-minute slices: 1 kWh grid charge, then the house uses 1 kWh from the battery, then 1 kWh PV charge"""
    return cumulative([0.0, 0.0, 1.0]), cumulative([0.0, 0.0, 0.0]), cumulative([1.0, 0.0, 0.0]), cumulative([0.0, 1.0, 0.0])


def test_settlement_netting():
    """Flows inside one settlement period net off: the same history gives a different grid share at 5 and 15 minutes"""
    failed = False
    pv, export, imported, load = netting_history()
    # 5 minutes: the house runs on the grid kWh (there is no PV part yet), then PV charges -> all PV
    share, steps = export_tax_refund_replay(pv, export, imported, load, 10.0, step=5)
    failed = check(failed, steps == 3 and close(share, 0.0), "5 minute settlement {} {}".format(share, steps))
    # 15 minutes: one period with 1 kWh PV, 1 kWh import and 1 kWh load nets to PV covering the house and the import charging the battery -> all grid
    share, steps = export_tax_refund_replay(pv, export, imported, load, 10.0, step=15)
    failed = check(failed, steps == 1 and close(share, 1.0), "15 minute settlement {} {}".format(share, steps))
    return failed


def run_refund_case(my_predbat, case, refund, refund_seed, mode=0, overrides=None, save=None):
    """Run one export budget test case through the Python engine with the export tax refund, returns the result tuple (and the prediction when save is set)"""
    args = setup_budget_case(my_predbat, case)
    for attr, value in (overrides or {}).items():
        setattr(my_predbat, attr, value)
    my_predbat.export_budget_mode = mode
    my_predbat.export_budget_seed = case["seed"] if mode else None
    my_predbat.metric_battery_export_tax_refund = refund
    my_predbat.export_tax_refund_seed = refund_seed
    my_predbat.prediction_kernel_enable = False
    pv, load = args["pv_step"], args["load_step"]
    prediction = Prediction(my_predbat, pv, pv, load, load, pv, load)
    result = prediction.run_prediction(args["charge_limit"], args["charge_window"], args["export_window"], args["export_limits"], PV_SCENARIO_NOMINAL, args["end_record"], save=save, cache=False)
    return (result, prediction) if save else result


def test_surplus_pv_charge_not_grid(my_predbat):
    """Surplus PV charging outside a forced charge is never grid charge, though the ECO model imports an AC-coupled inverter's conversion loss"""
    failed = False
    cases = {case["name"]: case for case in BUDGET_CASES}
    lossy = {"inverter_loss": 0.96}
    # PV charges the battery with no charge window, then it exports: the model imports the conversion loss while charging
    result, prediction = run_refund_case(my_predbat, cases["origin_cap_pv_charge"], 10.65, None, overrides=lossy, save="best")
    failed = check(failed, result[1] + result[2] > 0, "expected the ECO model's conversion-loss import, got none ({} {})".format(result[1], result[2]))
    failed = check(failed, close(prediction.export_tax_refund_planned_kwh, 0.0), "surplus PV charge refunded {} kWh".format(prediction.export_tax_refund_planned_kwh))
    grid_max = max(grid for grid, _, _ in prediction.predict_export_tax_refund.values())
    failed = check(failed, close(grid_max, 0.0), "surplus PV charge counted {} kWh as grid".format(grid_max))
    # A forced charge in the sun with the same losses still counts its import as grid, and the export refunds it
    result, prediction = run_refund_case(my_predbat, cases["origin_sunny_charge"], 10.65, None, overrides=lossy, save="best")
    failed = check(failed, prediction.export_tax_refund_planned_kwh > 1.0, "forced charge with PV refunded only {} kWh".format(prediction.export_tax_refund_planned_kwh))
    failed = check(failed, prediction.export_tax_refund_planned_kwh <= result[1] + result[2] + 1e-6, "refund {} above the import {}".format(prediction.export_tax_refund_planned_kwh, result[1] + result[2]))
    my_predbat.metric_battery_export_tax_refund = 0.0
    my_predbat.export_tax_refund_seed = None
    return failed


def test_engine_refund(my_predbat):
    """The refund lowers the plan cost by the rate times the stored grid energy exported, and changes nothing else"""
    failed = False
    cases = {case["name"]: case for case in BUDGET_CASES}
    rate = 10.65
    # (case, refund seed, refunded kWh): night grid charge then export 6 kWh, all grid; sunny charge 2.4 PV + 3.6 grid, then
    # export all 6 with the grid part first; house cover with a 0.2 grid seed exports 5 of which 2 is grid, none without a seed
    for name, refund_seed, refunded in (("origin_night_charge", None, 6.0), ("origin_sunny_charge", None, 3.6), ("origin_house_cover", 0.2, 2.0), ("origin_house_cover", None, 0.0)):
        base = run_refund_case(my_predbat, cases[name], 0.0, None)
        result = run_refund_case(my_predbat, cases[name], rate, refund_seed)
        failed = check(failed, close(base[0] - result[0], rate * refunded, 1e-3), "{} seed {} metric {} -> {} expected a {} refund".format(name, refund_seed, base[0], result[0], rate * refunded))
        failed = check(failed, base[3] == result[3] and base[5] == result[5], "{} the refund changed the export or SoC".format(name))
    my_predbat.metric_battery_export_tax_refund = 0.0
    my_predbat.export_tax_refund_seed = None
    return failed


def test_config_and_seed(my_predbat):
    """The setting is read and checked, ignored with pv_origin, and the seed hook replays history only when it is on"""
    failed = False
    saved_args = {key: my_predbat.args.get(key) for key in ("export_budget_mode", "export_tax_refund_settlement_minutes")}
    saved_value = my_predbat.config_index["metric_battery_export_tax_refund"].get("value")
    saved_expert_mode = my_predbat.config_index["expert_mode"].get("value")
    # The setting is gated on expert_mode, like metric_battery_cycle
    my_predbat.expose_config("expert_mode", True, force_ha=True)
    try:
        for mode, value, expect in (("off", 10.65, 10.65), ("pv_equivalent", 10.65, 10.65), ("pv_origin", 10.65, 0.0), ("off", 0.0, 0.0)):
            my_predbat.args["export_budget_mode"] = mode
            my_predbat.expose_config("metric_battery_export_tax_refund", value, force_ha=True)
            my_predbat.fetch_config_options()
            failed = check(failed, close(my_predbat.metric_battery_export_tax_refund, expect), "config {} {} parsed as {}".format(mode, value, my_predbat.metric_battery_export_tax_refund))
        # Expert mode off: the setting is hidden and the refund is off, whatever it was set to
        my_predbat.args["export_budget_mode"] = "off"
        my_predbat.expose_config("metric_battery_export_tax_refund", 10.65, force_ha=True)
        my_predbat.expose_config("expert_mode", False, force_ha=True)
        my_predbat.fetch_config_options()
        failed = check(failed, close(my_predbat.metric_battery_export_tax_refund, 0.0), "expert mode off left the refund at {}".format(my_predbat.metric_battery_export_tax_refund))
        my_predbat.expose_config("expert_mode", True, force_ha=True)
        # Settlement period: default 15, multiples of 5 from 5 to 60, anything else falls back to 15
        my_predbat.args.pop("export_tax_refund_settlement_minutes", None)
        my_predbat.fetch_config_options()
        failed = check(failed, my_predbat.export_tax_refund_settlement_minutes == 15, "settlement default {}".format(my_predbat.export_tax_refund_settlement_minutes))
        for value, expect in ((5, 5), (30, 30), (60, 60), (7, 15), (90, 15), (0, 15), ("abc", 15)):
            my_predbat.args["export_tax_refund_settlement_minutes"] = value
            my_predbat.fetch_config_options()
            failed = check(failed, my_predbat.export_tax_refund_settlement_minutes == expect, "settlement {} parsed as {}".format(value, my_predbat.export_tax_refund_settlement_minutes))
        n = 4
        my_predbat.pv_today = cumulative([0.0] * n)
        my_predbat.export_today = cumulative([0.0] * n)
        my_predbat.import_today = cumulative([1.0] * n)
        my_predbat.load_minutes = cumulative([0.0] * n)
        my_predbat.soc_max = 10.0
        my_predbat.fetch_export_budget_soc_history = lambda: {}
        my_predbat.metric_battery_export_tax_refund = 10.65
        my_predbat.update_export_tax_refund_seed()
        failed = check(failed, my_predbat.export_tax_refund_seed is not None and close(my_predbat.export_tax_refund_seed, 1.0), "seed hook gave {}".format(my_predbat.export_tax_refund_seed))
        # The seed replays at the configured settlement period
        my_predbat.pv_today, my_predbat.export_today, my_predbat.import_today, my_predbat.load_minutes = netting_history()
        for settlement, expect in ((5, 0.0), (15, 1.0)):
            my_predbat.export_tax_refund_settlement_minutes = settlement
            my_predbat.update_export_tax_refund_seed()
            failed = check(failed, my_predbat.export_tax_refund_seed is not None and close(my_predbat.export_tax_refund_seed, expect), "seed hook at {} minutes gave {}".format(settlement, my_predbat.export_tax_refund_seed))
        my_predbat.metric_battery_export_tax_refund = 0.0
        my_predbat.update_export_tax_refund_seed()
        failed = check(failed, my_predbat.export_tax_refund_seed is None, "seed hook with the refund off left {}".format(my_predbat.export_tax_refund_seed))
    finally:
        del my_predbat.fetch_export_budget_soc_history
        for key, value in saved_args.items():
            if value is None:
                my_predbat.args.pop(key, None)
            else:
                my_predbat.args[key] = value
        my_predbat.expose_config("metric_battery_export_tax_refund", saved_value, force_ha=True)
        my_predbat.expose_config("expert_mode", saved_expert_mode, force_ha=True)
        my_predbat.fetch_config_options()
    return failed


def test_export_ranking(my_predbat):
    """With the refund on, forced exports are ranked on export rate + refund; freeze exports and charges are unchanged"""
    failed = False
    saved = {
        attr: getattr(my_predbat, attr, None)
        for attr in (
            "minutes_now",
            "calculate_best_charge",
            "calculate_best_export",
            "set_charge_freeze",
            "set_export_freeze",
            "carbon_enable",
            "inverter_loss",
            "battery_loss",
            "battery_loss_discharge",
            "metric_battery_cycle",
            "metric_self_sufficiency",
            "metric_battery_export_tax_refund",
            "calculate_export_first",
            "prediction",
        )
    }
    try:
        my_predbat.minutes_now = 0
        my_predbat.calculate_best_charge = True
        my_predbat.calculate_best_export = True
        my_predbat.calculate_export_first = True
        my_predbat.set_charge_freeze = False
        my_predbat.set_export_freeze = True
        my_predbat.carbon_enable = False
        my_predbat.inverter_loss = 0.96
        my_predbat.battery_loss = 0.97
        my_predbat.battery_loss_discharge = 0.97
        my_predbat.metric_battery_cycle = 0.5
        my_predbat.metric_self_sufficiency = 0.0
        pv_step = {m: 0.5 for m in range(0, my_predbat.forecast_minutes, 5)}
        my_predbat.prediction = Prediction(my_predbat, pv_step, pv_step, pv_step, pv_step)
        charge_windows = [{"start": 120, "end": 180, "average": 20.0}]
        export_windows = [{"start": 1080, "end": 1140, "average": 15.0}]

        def links(refund):
            my_predbat.metric_battery_export_tax_refund = refund
            _sort, window_links, _set, _links = my_predbat.sort_window_by_price_combined(charge_windows, export_windows)
            return {link["type"]: link["average"] for link in window_links.values()}

        def banded(value):
            # sort_window_by_price_combined rounds an export to 0.1, then bands it to 0.2
            return dp1(dp1(value) / 2) * 2

        off = links(0.0)
        on = links(10.65)
        failed = check(failed, close(off["d"], banded(15.0 * 0.96 * 0.97 - 0.5)), "export ranked {} with the refund off".format(off["d"]))
        failed = check(failed, close(on["d"], banded((15.0 + 10.65) * 0.96 * 0.97 - 0.5)), "export ranked {} with the refund on".format(on["d"]))
        failed = check(failed, on["d"] > on["c"] > off["d"], "with the refund the export {} should outrank the charge {} it did not before ({})".format(on["d"], on["c"], off["d"]))
        failed = check(failed, on["c"] == off["c"] and on["df"] == off["df"], "the refund changed the charge ({} vs {}) or freeze export ({} vs {}) ranking".format(on["c"], off["c"], on["df"], off["df"]))
    finally:
        for attr, value in saved.items():
            setattr(my_predbat, attr, value)
    return failed


def test_publish_sensor(my_predbat):
    """predbat.export_tax_refund publishes the planned refund, the stored grid energy now and its forecast; nothing when off"""
    failed = False
    entity = my_predbat.prefix + ".export_tax_refund"
    saved = {attr: getattr(my_predbat, attr, None) for attr in ("metric_battery_export_tax_refund", "export_tax_refund_seed", "export_tax_refund_planned_kwh", "predict_export_tax_refund", "soc_kw", "export_tax_refund_settlement_minutes")}
    try:
        my_predbat.dashboard_values.pop(entity, None)
        my_predbat.metric_battery_export_tax_refund = 0.0
        my_predbat.publish_export_tax_refund()
        failed = check(failed, entity not in my_predbat.dashboard_values, "sensor published with the refund off")
        my_predbat.metric_battery_export_tax_refund = 10.65
        my_predbat.export_tax_refund_seed = 0.5
        my_predbat.soc_kw = 8.0
        my_predbat.export_tax_refund_settlement_minutes = 15
        my_predbat.export_tax_refund_planned_kwh = 3.0
        my_predbat.predict_export_tax_refund = {0: (4.0, 4.0, 0.0), 5: (3.5, 4.0, 0.48)}
        my_predbat.publish_export_tax_refund()
        item = my_predbat.dashboard_values.get(entity, {})
        attributes = item.get("attributes", {})
        failed = check(failed, close(float(item.get("state", -1)), 3.0), "sensor state {}".format(item.get("state")))
        failed = check(failed, close(attributes.get("planned_refund_value", -1), 31.95) and close(attributes.get("grid_part_kwh", -1), 4.0) and close(attributes.get("pv_part_kwh", -1), 4.0), "sensor attributes {}".format(attributes))
        failed = check(failed, close(attributes.get("grid_share_now", -1), 50.0) and attributes.get("settlement_minutes") == 15 and len(attributes.get("results", {})) >= 1, "sensor attributes {}".format(attributes))
    finally:
        for attr, value in saved.items():
            setattr(my_predbat, attr, value)
        my_predbat.dashboard_values.pop(entity, None)
    return failed


def run_export_tax_refund_tests(my_predbat):
    """Run the export tax refund ledger tests, returns True on failure"""
    print("**** Running export tax refund tests ****")
    failed = False
    failed |= test_pv_origin_unchanged()
    failed |= test_draw_orders()
    failed |= test_zonneplan_example()
    failed |= test_mixed_evening()
    failed |= test_house_share()
    failed |= test_charge_pv_frac()
    failed |= test_replay()
    failed |= test_settlement_netting()
    from tests.test_kernel_parity import snapshot_scenario_state, restore_scenario_state

    state = snapshot_scenario_state(my_predbat)
    saved = {attr: getattr(my_predbat, attr, None) for attr in ("pv_today", "export_today", "import_today", "load_minutes", "soc_max", "export_tax_refund_seed", "metric_battery_export_tax_refund")}
    try:
        failed |= test_engine_refund(my_predbat)
        failed |= test_surplus_pv_charge_not_grid(my_predbat)
        failed |= test_export_ranking(my_predbat)
        failed |= test_publish_sensor(my_predbat)
        failed |= test_config_and_seed(my_predbat)
    finally:
        for attr, value in saved.items():
            setattr(my_predbat, attr, value)
        restore_scenario_state(my_predbat, state)
    return failed
