# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
# fmt off
# pylint: disable=consider-using-f-string
# pylint: disable=line-too-long
# pylint: disable=attribute-defined-outside-init
"""Tests for the prototype per-inverter battery model (per_inverter_model, #830)."""

from types import SimpleNamespace

from const import EXPORT_MODE_TARGET, MINUTE_WATT
from fleet_batteries import PER_INVERTER_MODEL_JUDGE, PER_INVERTER_MODEL_OFF, PER_INVERTER_MODEL_PLAN, FleetBatteries, parse_demand_sequence, parse_per_inverter_model, share_by_weight
from prediction import Prediction
from utils import pack_export_limit
from tests.test_infra import reset_inverter, reset_rates

HOURS = 12


def run_per_inverter_model_tests(my_predbat):
    """Run the per-inverter model tests"""
    failed = False
    try:
        for test in (
            test_parse,
            test_share_by_weight,
            test_not_used_when_it_does_not_apply,
            test_identical_inverters_match_the_aggregate,
            test_export_falls_when_an_inverter_empties,
            test_charge_falls_when_an_inverter_fills,
            test_low_power_charge_reaches_the_target,
            test_inverters_stay_level_with_the_aggregate,
            test_judge_only_changes_saved_runs,
            test_plan_turns_the_kernel_off,
            test_temperature_cap_is_per_inverter,
            test_parse_demand_sequence,
            test_sequence_orders_the_house_load,
            test_sequence_spills_at_full_rate_and_at_reserve,
            test_sequence_does_not_order_an_export,
            test_sequence_changes_a_later_export,
            test_settings_from_apps_yaml,
        ):
            print("**** {} ****".format(test.__name__))
            if test(my_predbat):
                failed = True
            else:
                print("PASS")
    finally:
        my_predbat.per_inverter_model = PER_INVERTER_MODEL_OFF
        my_predbat.fleet_demand_sequence = []
        my_predbat.prediction_kernel_enable = False
        my_predbat.battery_temperature_charge_curve = {}
        my_predbat.set_charge_low_power = False
        reset_inverter(my_predbat)
    return failed


def check(condition, message):
    """Print an error and return True when condition does not hold"""
    if not condition:
        print("ERROR: {}".format(message))
    return not condition


def inverter(soc, cap, watts, reserve=0.0):
    """One inverter as the model reads it"""
    rate = watts / MINUTE_WATT
    return SimpleNamespace(soc_kw=soc, soc_max=cap, reserve=reserve, battery_rate_max_charge=rate, battery_rate_max_discharge=rate, battery_rate_max_export=rate, battery_rate_min=0.0)


def setup_fleet(my_predbat, inverters, mode, load_kw=0.0):
    """Put a fleet on the fixture, its totals as fetch_inverter_data() adds them up, and return a Prediction of it"""
    reset_inverter(my_predbat)
    my_predbat.forecast_minutes = HOURS * 60
    my_predbat.end_record = HOURS * 60
    my_predbat.inverters = inverters
    my_predbat.num_inverters = len(inverters)
    my_predbat.soc_kw = sum(item.soc_kw for item in inverters)
    my_predbat.soc_max = sum(item.soc_max for item in inverters)
    my_predbat.reserve = sum(item.reserve for item in inverters)
    rate = sum(item.battery_rate_max_charge for item in inverters)
    my_predbat.battery_rate_max_charge = my_predbat.battery_rate_max_charge_dc = my_predbat.battery_rate_max_discharge = my_predbat.battery_rate_max_export = rate
    my_predbat.charge_rate_now = my_predbat.discharge_rate_now = my_predbat.inverter_limit = rate
    my_predbat.export_limit = 1.0
    my_predbat.per_inverter_model = mode
    reset_rates(my_predbat, 10.0, 15.0)
    pv_step = {minute: 0.0 for minute in range(0, my_predbat.forecast_minutes, 5)}
    load_step = {minute: load_kw / 12 for minute in range(0, my_predbat.forecast_minutes, 5)}
    return Prediction(my_predbat, pv_step, pv_step, load_step, load_step)


def window(my_predbat, start, end):
    """One window, in minutes from now"""
    return [{"start": my_predbat.minutes_now + start, "end": my_predbat.minutes_now + end, "average": 10.0}]


def simulate(my_predbat, prediction, charge=None, export=None, save="test"):
    """Simulate a charge window to full and/or an export window to empty, returning (result, SoC by minute)"""
    result = prediction.run_prediction(
        [my_predbat.soc_max] if charge else [],
        window(my_predbat, *charge) if charge else [],
        window(my_predbat, *export) if export else [],
        [pack_export_limit(EXPORT_MODE_TARGET, 0)] if export else [],
        False,
        my_predbat.end_record,
        save=save,
    )
    return result, result[11]


def uneven_fleet(soc_fraction=1.0):
    """A small fast battery beside a big slow one"""
    return [inverter(12.0 * soc_fraction, 12.0, 6000), inverter(18.0 * soc_fraction, 18.0, 3600)]


def test_parse(my_predbat):
    """Every spelling YAML can give a mode, and that on is refused as it does not say which mode"""
    failed = False
    for value, mode, warns in ((None, "off", False), (False, "off", False), ("off", "off", False), ("Judge", "judge", False), (" plan ", "plan", False), (True, "off", True), ("1", "off", True)):
        result, warning = parse_per_inverter_model(value)
        failed |= check(result == mode and bool(warning) == warns, "{!r} gave {} {}".format(value, result, warning))
    return failed


def test_share_by_weight(my_predbat):
    """Shares follow the weights, and what a full member cannot take goes to the others"""
    failed = check(share_by_weight(3.0, [5.0, 5.0], [2.0, 1.0]) == [2.0, 1.0], "shares do not follow the weights")
    failed |= check(share_by_weight(3.0, [0.5, 5.0], [2.0, 1.0]) == [0.5, 2.5], "the spill did not go to the other member")
    failed |= check(share_by_weight(9.0, [1.0, 2.0], [1.0, 1.0]) == [1.0, 2.0], "more was shared than there is room for")
    return failed


def test_not_used_when_it_does_not_apply(my_predbat):
    """Off, one inverter, a what-if battery size and a prediction with its own SoC all stay on the aggregate model"""
    failed = check(setup_fleet(my_predbat, uneven_fleet(), PER_INVERTER_MODEL_OFF).fleet_batteries is None, "active when off")
    failed |= check(setup_fleet(my_predbat, uneven_fleet()[:1], PER_INVERTER_MODEL_PLAN).fleet_batteries is None, "active for one inverter")
    failed |= check(FleetBatteries.from_inverters(uneven_fleet(), 10.0, 60.0) is None, "active for another battery size")
    prediction = setup_fleet(my_predbat, uneven_fleet(), PER_INVERTER_MODEL_PLAN)
    failed |= check(prediction.fleet_batteries is not None, "not active for two inverters")
    step = prediction.pv_forecast_minute_step
    failed |= check(Prediction(my_predbat, step, step, step, step, soc_kw=1.0).fleet_batteries is None, "active for a prediction given its own SoC")
    return failed


def test_identical_inverters_match_the_aggregate(my_predbat):
    """Two identical inverters are one battery, so charging, exporting and serving the house all match the aggregate model"""
    runs = []
    for mode in (PER_INVERTER_MODEL_OFF, PER_INVERTER_MODEL_PLAN):
        prediction = setup_fleet(my_predbat, [inverter(5.0, 10.0, 3000), inverter(5.0, 10.0, 3000)], mode, load_kw=0.5)
        my_predbat.prediction_kernel_enable = False
        runs.append(simulate(my_predbat, prediction, charge=(0, 180), export=(240, 400)))
    (aggregate, aggregate_soc), (fleet, fleet_soc) = runs
    failed = check(abs(aggregate[0] - fleet[0]) < 0.001, "metric {} per inverter against {}".format(fleet[0], aggregate[0]))
    worst = max(abs(aggregate_soc[minute] - fleet_soc[minute]) for minute in aggregate_soc)
    return failed | check(worst < 0.002, "SoC differs by {} kWh".format(worst))


def test_export_falls_when_an_inverter_empties(my_predbat):
    """The 12kWh 6kW inverter is empty after two hours, so only 3.6kW is left to export the other's last 10.8kWh"""
    _, soc = simulate(my_predbat, setup_fleet(my_predbat, uneven_fleet(), PER_INVERTER_MODEL_PLAN), export=(0, 300))
    failed = check(abs(soc[120] - 10.8) < 0.05, "SoC {} after two hours, expected 10.8".format(soc[120]))
    failed |= check(abs(soc[180] - 7.2) < 0.05, "SoC {} after three hours, expected 7.2".format(soc[180]))
    _, soc = simulate(my_predbat, setup_fleet(my_predbat, uneven_fleet(), PER_INVERTER_MODEL_OFF), export=(0, 300))
    return failed | check(abs(soc[180] - 1.2) < 0.05, "the aggregate model gave {} after three hours, expected 1.2".format(soc[180]))


def test_charge_falls_when_an_inverter_fills(my_predbat):
    """The same from empty: 19.2kWh in after two hours at 9.6kW, then only 3.6kW"""
    _, soc = simulate(my_predbat, setup_fleet(my_predbat, uneven_fleet(0.0), PER_INVERTER_MODEL_PLAN), charge=(0, 300))
    failed = check(abs(soc[120] - 19.2) < 0.05, "SoC {} after two hours, expected 19.2".format(soc[120]))
    return failed | check(abs(soc[180] - 22.8) < 0.05, "SoC {} after three hours, expected 22.8".format(soc[180]))


def test_low_power_charge_reaches_the_target(my_predbat):
    """With low power charging each inverter slows on its own, and both are still full at the end of a window long enough"""
    my_predbat.set_charge_low_power = True
    prediction = setup_fleet(my_predbat, uneven_fleet(0.5), PER_INVERTER_MODEL_PLAN)
    _, soc = simulate(my_predbat, prediction, charge=(0, 360))
    my_predbat.set_charge_low_power = False
    failed = check(soc[360] > 29.7, "SoC {} at the end of the window, expected full".format(soc[360]))
    return failed | check(soc[60] - soc[0] < 7.0, "charged {} kWh in the first hour, so not at low power".format(soc[60] - soc[0]))


def test_inverters_stay_level_with_the_aggregate(my_predbat):
    """The inverters' SoCs add up to the aggregate after every move, within their own limits"""
    fleet = FleetBatteries.from_inverters([inverter(3.0, 12.0, 6000, 0.5), inverter(17.0, 18.0, 3600, 0.7)], 20.0, 30.0)
    fleet.set_curves(fleet.build_curves([(None, None), (None, None)], 20))
    failed = False
    total = 20.0
    for step in range(200):
        if step % 100 < 50:
            change = -fleet.discharge_step_limit(0.16, 1.0, 5, 0.95, export=step % 2 == 0) / 0.95
        else:
            # Half as much again as the rates allow, as a path the model does not limit can ask for
            change = min(fleet.charge_step_limit(0.16, 1.0, 5, 0.95) * 1.5, 30.0 - total)
        total += change
        fleet.apply(change)
        inside = all(reserve - 1e-6 <= soc <= cap + 1e-6 for soc, cap, reserve in zip(fleet.soc, fleet.cap, fleet.reserve))
        if check(abs(sum(fleet.soc) - total) < 1e-6 and inside, "step {}: SoCs {} against a total of {}".format(step, fleet.soc, total)):
            failed = True
            break
    return failed


def test_judge_only_changes_saved_runs(my_predbat):
    """Judge scores a candidate plan on the aggregate model and the saved plan per inverter"""
    candidate, _ = simulate(my_predbat, setup_fleet(my_predbat, uneven_fleet(), PER_INVERTER_MODEL_JUDGE), export=(0, 180), save=None)
    saved, _ = simulate(my_predbat, setup_fleet(my_predbat, uneven_fleet(), PER_INVERTER_MODEL_JUDGE), export=(0, 180))
    aggregate, _ = simulate(my_predbat, setup_fleet(my_predbat, uneven_fleet(), PER_INVERTER_MODEL_OFF), export=(0, 180))
    fleet, _ = simulate(my_predbat, setup_fleet(my_predbat, uneven_fleet(), PER_INVERTER_MODEL_PLAN), export=(0, 180), save=None)
    failed = check(candidate[3] == aggregate[3], "a candidate exported {} against {} for the aggregate model".format(candidate[3], aggregate[3]))
    failed |= check(saved[3] == fleet[3], "the saved plan exported {} against {} for plan mode".format(saved[3], fleet[3]))
    return failed | check(saved[3] < candidate[3] - 5, "the two models exported much the same: {} and {}".format(saved[3], candidate[3]))


def test_plan_turns_the_kernel_off(my_predbat):
    """The kernel does not have the model: plan mode must not use it, judge and off still do, as does a single inverter"""
    failed = False
    for inverters, mode, expected in ((uneven_fleet(), PER_INVERTER_MODEL_OFF, True), (uneven_fleet(), PER_INVERTER_MODEL_JUDGE, True), (uneven_fleet(), PER_INVERTER_MODEL_PLAN, False), (uneven_fleet()[:1], PER_INVERTER_MODEL_PLAN, True)):
        my_predbat.prediction_kernel_enable = True
        prediction = setup_fleet(my_predbat, inverters, mode)
        failed |= check(prediction.prediction_kernel_enable == expected and (expected or prediction.kernel_handle == 0), "kernel {} for {} inverter(s) in mode {}".format(prediction.prediction_kernel_enable, len(inverters), mode))
    my_predbat.prediction_kernel_enable = False
    return failed


def test_temperature_cap_is_per_inverter(my_predbat):
    """A 0.33C cap holds the 12kWh 6kW inverter to 3.96kW but leaves the 18kWh 3.6kW one alone (0.2C)"""
    my_predbat.battery_temperature_charge_curve = {20: 0.33}
    my_predbat.battery_temperature = 20
    my_predbat.battery_temperature_prediction = {}
    prediction = setup_fleet(my_predbat, uneven_fleet(0.0), PER_INVERTER_MODEL_PLAN)
    _, soc = simulate(my_predbat, prediction, charge=(0, 60))
    my_predbat.battery_temperature_charge_curve = {}
    return check(abs(soc[60] - (3.96 + 3.6)) < 0.05, "charged {} kWh in an hour, expected 7.56".format(soc[60]))


def sequence_of(*entries):
    """A checked sequence from (inverter_num, sequence, weight) entries"""
    return [{"inverter_num": number, "sequence": level, "weight": float(weight)} for number, level, weight in entries]


def step_fleet(inverters, sequence, discharge_kwh, export=False):
    """The kWh each inverter gives when the fleet discharges discharge_kwh in one lossless 5 minute step"""
    total = sum(item.soc_kw for item in inverters)
    fleet = FleetBatteries.from_inverters(inverters, total, sum(item.soc_max for item in inverters), sequence).copy()
    fleet.set_curves(fleet.build_curves([(None, None)] * len(inverters), 20))
    fleet.discharge_step_limit(sum(item.battery_rate_max_discharge for item in inverters), 1.0, 5, 1.0, export=export)
    fleet.apply(-discharge_kwh)
    return [item.soc_kw - soc for item, soc in zip(inverters, fleet.soc)]


def near(values, expected):
    """True when two lists of kWh agree"""
    return len(values) == len(expected) and all(abs(value - want) < 1e-6 for value, want in zip(values, expected))


def test_parse_demand_sequence(my_predbat):
    """Usable entries are kept, with a default weight, and the rest are dropped with a warning each"""
    entries, warnings = parse_demand_sequence([{"inverter_num": "1", "sequence": 0}, {"inverter_num": 0, "sequence": 1, "weight": 80}], 2)
    failed = check(entries == sequence_of((1, 0, 100), (0, 1, 80)) and not warnings, "valid entries gave {} {}".format(entries, warnings))
    bad = [{"inverter_num": 2, "sequence": 0}, {"inverter_num": 0}, {"inverter_num": 0, "sequence": 0, "weight": 0}, "text", {"inverter_num": 1, "sequence": 0}, {"inverter_num": 1, "sequence": 1}]
    entries, warnings = parse_demand_sequence(bad, 2)
    failed |= check(entries == sequence_of((1, 0, 100)) and len(warnings) == 5, "bad entries gave {} {}".format(entries, warnings))
    failed |= check(parse_demand_sequence(None, 2) == ([], []), "an unset sequence is not empty")
    return failed | check(len(parse_demand_sequence("1,0", 2)[1]) == 1, "a sequence that is not a list gave no warning")


def test_sequence_orders_the_house_load(my_predbat):
    """The first in the sequence takes the whole load, a shared place splits it by weight, and unlisted inverters come last"""
    fleet = [inverter(5.0, 10.0, 3000), inverter(5.0, 10.0, 3000), inverter(5.0, 10.0, 6000)]
    failed = check(near(step_fleet(fleet, [], 0.2), [0.05, 0.05, 0.1]), "no sequence does not share by rate")
    failed |= check(near(step_fleet(fleet, sequence_of((1, 0, 100)), 0.2), [0.0, 0.2, 0.0]), "the first inverter did not take the load")
    failed |= check(near(step_fleet(fleet, sequence_of((2, 1, 100), (0, 0, 75), (1, 0, 25)), 0.2), [0.15, 0.05, 0.0]), "a shared place was not split by weight")
    return failed


def test_sequence_spills_at_full_rate_and_at_reserve(my_predbat):
    """What the first cannot supply, at its full rate or down to its reserve, comes from the next and then from the unlisted"""
    fleet = [inverter(5.0, 10.0, 3000), inverter(5.0, 10.0, 3000), inverter(5.0, 10.0, 6000)]
    failed = check(near(step_fleet(fleet, sequence_of((1, 0, 100), (0, 1, 100)), 0.6), [0.25, 0.25, 0.1]), "load above the first two inverters' rates did not reach the third")
    fleet = [inverter(5.0, 10.0, 3000, 1.0), inverter(1.1, 10.0, 3000, 1.0)]
    return failed | check(near(step_fleet(fleet, sequence_of((1, 0, 100)), 0.2), [0.1, 0.1]), "load below the first inverter's reserve did not reach the next")


def test_sequence_does_not_order_an_export(my_predbat):
    """A forced export is shared by rate whatever the sequence says, as Predbat sets it on every inverter"""
    fleet = [inverter(5.0, 10.0, 3000), inverter(5.0, 10.0, 6000)]
    return check(near(step_fleet(fleet, sequence_of((0, 0, 100)), 0.3, export=True), [0.1, 0.2]), "the sequence changed how an export is shared")


def test_sequence_changes_a_later_export(my_predbat):
    """House load runs down whichever inverter goes first, so the export that follows depends on the order"""
    left = []
    for sequence in (sequence_of((0, 0, 100)), sequence_of((1, 0, 100))):
        my_predbat.fleet_demand_sequence = sequence
        _, soc = simulate(my_predbat, setup_fleet(my_predbat, uneven_fleet(), PER_INVERTER_MODEL_PLAN, load_kw=1.5), export=(360, 480))
        left.append((soc[360], soc[480]))
    my_predbat.fleet_demand_sequence = []
    (fast_before, fast_after), (slow_before, slow_after) = left
    failed = check(abs(fast_before - 21.0) < 0.05 and abs(slow_before - 21.0) < 0.05, "the fleet SoC before the export is {} and {}, expected 21".format(fast_before, slow_before))
    # 9kWh of load first: the 6kW inverter has 3kWh left when it went first, and all 12kWh when it did not
    failed |= check(abs(fast_after - 10.8) < 0.1, "{} left with the fast inverter first, expected 10.8".format(fast_after))
    return failed | check(abs(slow_after - 1.8) < 0.1, "{} left with the slow inverter first, expected 1.8".format(slow_after))


def test_settings_from_apps_yaml(my_predbat):
    """fetch_config_options reads both settings, and leaves them off when they are not set"""
    failed = False
    saved = my_predbat.args.copy()
    try:
        my_predbat.args["num_inverters"] = 2
        my_predbat.args["per_inverter_model"] = "judge"
        my_predbat.args["demand_discharge_sequence"] = [{"inverter_num": 1, "sequence": 0}]
        my_predbat.fetch_config_options()
        failed |= check(my_predbat.per_inverter_model == PER_INVERTER_MODEL_JUDGE and my_predbat.fleet_demand_sequence == sequence_of((1, 0, 100)), "read {} {}".format(my_predbat.per_inverter_model, my_predbat.fleet_demand_sequence))
        del my_predbat.args["per_inverter_model"], my_predbat.args["demand_discharge_sequence"]
        my_predbat.fetch_config_options()
        failed |= check(my_predbat.per_inverter_model == PER_INVERTER_MODEL_OFF and my_predbat.fleet_demand_sequence == [], "not off when unset")
    finally:
        my_predbat.args = saved
    return failed
