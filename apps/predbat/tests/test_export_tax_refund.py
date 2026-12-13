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

from export_budget import (
    EXPORT_BUDGET_PV_ORIGIN,
    EXPORT_BUDGET_ORDER_HOUSE_GRID_FIRST,
    EXPORT_BUDGET_ORDER_EXPORT_GRID_FIRST,
    export_budget_draw,
    export_budget_house_from_battery,
    export_budget_house_share,
    export_budget_ledger_step,
    export_budget_update,
)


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


def run_export_tax_refund_tests(my_predbat):
    """Run the export tax refund ledger tests, returns True on failure"""
    print("**** Running export tax refund tests ****")
    failed = False
    failed |= test_pv_origin_unchanged()
    failed |= test_draw_orders()
    failed |= test_zonneplan_example()
    failed |= test_mixed_evening()
    failed |= test_house_share()
    return failed
