# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
# fmt off
# pylint: disable=consider-using-f-string
# pylint: disable=line-too-long
# pylint: disable=attribute-defined-outside-init

from types import SimpleNamespace

from const import PREDICT_STEP
from prediction import Prediction
from utils import derive_fleet_power_curves, describe_fleet_fractions, fleet_charge_opens_in, fleet_charge_windows_ahead, fleet_curves_cached, parse_demand_sequence


def _inverter(soc, cap, reserve_percent=4, rate_kw=2.6):
    """
    Build an inverter dictionary with the fields the curve derivation reads
    """
    return {"soc_kw": soc, "soc_max": cap, "reserve": cap * reserve_percent / 100.0, "battery_rate_max_charge": rate_kw / 60.0, "battery_rate_max_discharge": rate_kw / 60.0}


def test_fleet_power_curves(my_predbat):
    """
    Test the derived multi-inverter power curves: single inverter bypass, depleted inverters dropping out, full inverters
    dropping out, held inverters, the per-battery taper and the sparse output
    """
    failed = False

    # One inverter, nothing to derive
    charge, discharge = derive_fleet_power_curves([_inverter(5.0, 10.0)], 5.0)
    if charge is not None or discharge is not None:
        print("ERROR: A single inverter should give no derived curves, got {} {}".format(charge, discharge))
        failed = True

    # Two identical inverters, half full: both deliver until both are at reserve, so the discharge curve is flat above reserve
    inverters = [_inverter(5.0, 10.0), _inverter(5.0, 10.0)]
    charge, discharge = derive_fleet_power_curves(inverters, 10.0)
    if discharge.get(50, 1.0) != 1.0 or discharge.get(10, 1.0) != 1.0:
        print("ERROR: Identical inverters should deliver the full rate above reserve, got {}".format(discharge))
        failed = True
    if discharge.get(4, 1.0) != 0.0 or discharge.get(0, 1.0) != 0.0:
        print("ERROR: Nothing should be delivered at reserve, got {}".format(discharge))
        failed = True

    # Different reserves: the inverter with the higher reserve drops out first and the fleet rate halves until the other reaches its own
    inverters = [_inverter(5.0, 10.0, reserve_percent=4), _inverter(5.0, 10.0, reserve_percent=50)]
    charge, discharge = derive_fleet_power_curves(inverters, 10.0)
    if abs(discharge.get(30, 1.0) - 0.5) > 0.01 or discharge.get(60, 1.0) != 1.0 or discharge.get(4, 1.0) != 0.0:
        print("ERROR: The higher reserve should drop out first, got {} at 30, {} at 60 and {} at 4".format(discharge.get(30, 1.0), discharge.get(60, 1.0), discharge.get(4, 1.0)))
        failed = True

    # A discharge goes down from today's state: with one inverter run down, only the other can deliver, where a level fleet at the same total delivers from both
    uneven_today = derive_fleet_power_curves([_inverter(10.0, 10.0), _inverter(2.0, 10.0)], 12.0)
    level_today = derive_fleet_power_curves([_inverter(6.0, 10.0), _inverter(6.0, 10.0)], 12.0)
    if abs(uneven_today[1].get(30, 1.0) - 0.5) > 0.01 or level_today[1].get(30, 1.0) != 1.0:
        print("ERROR: An inverter run down today should limit a discharge to the other's rate, got {} against {} for a level fleet".format(uneven_today[1].get(30, 1.0), level_today[1].get(30, 1.0)))
        failed = True
    if uneven_today[0] == level_today[0]:
        print("ERROR: The charge curve should follow today's state")
        failed = True

    # After a charge the inverters are where it leaves them (#830): an hour gives the run-down inverter 2.6 kWh, still short of the other, and 200 minutes fill both
    uneven = [_inverter(10.0, 10.0), _inverter(2.0, 10.0)]
    hour = derive_fleet_power_curves(uneven, 12.0, charge_minutes=60)[1]
    long = derive_fleet_power_curves(uneven, 12.0, charge_minutes=200)[1]
    if abs(hour.get(30, 1.0) - 0.5) > 0.01 or long.get(30, 1.0) != 1.0:
        print("ERROR: A short charge should leave the imbalance and a long one level the fleet, got {} after an hour and {} after 200 minutes".format(hour.get(30, 1.0), long.get(30, 1.0)))
        failed = True
    # The charge follows the taper: at 25% of the rate the run-down inverter gains a quarter as much and is still short after 200 minutes
    slow = derive_fleet_power_curves(uneven, 12.0, battery_charge_curve={pc: 0.25 for pc in range(101)}, charge_minutes=200)[1]
    if abs(slow.get(30, 1.0) - 0.5) > 0.01:
        print("ERROR: A tapered charge should leave the run-down inverter short, got {}".format(slow.get(30, 1.0)))
        failed = True

    # The charge windows long enough to level the fleet: contiguous slots merge, short and past ones do not count, and the charge adds up
    slots = [{"start": 780 + 30 * n, "end": 810 + 30 * n} for n in range(6)]
    if fleet_charge_windows_ahead(slots, 700) != [(260, 180)] or fleet_charge_windows_ahead(slots, 800) != [(160, 160)]:
        print("ERROR: Contiguous charge slots should merge into one window, got {} and {}".format(fleet_charge_windows_ahead(slots, 700), fleet_charge_windows_ahead(slots, 800)))
        failed = True
    if fleet_charge_windows_ahead(slots, 950) != [] or fleet_charge_windows_ahead([{"start": 780, "end": 810}, {"start": 900, "end": 930}], 700) != [] or fleet_charge_windows_ahead(None, 700) != []:
        print("ERROR: A passed or short window should not count")
        failed = True
    two = [{"start": 240, "end": 420}, {"start": 780, "end": 810}, {"start": 900, "end": 990}]
    if fleet_charge_windows_ahead(two, 200) != [(220, 180), (790, 270)]:
        print("ERROR: Each long window should add its charge to the earlier ones, got {}".format(fleet_charge_windows_ahead(two, 200)))
        failed = True

    # A full inverter stops charging: charge curve halves near the top for a pair where one is already full
    inverters = [_inverter(10.0, 10.0), _inverter(2.0, 10.0)]
    charge, discharge = derive_fleet_power_curves(inverters, 12.0)
    if abs(charge.get(70, 1.0) - 0.5) > 0.01:
        print("ERROR: With one inverter full only half the fleet charge rate should remain, got {}".format(charge.get(70, 1.0)))
        failed = True

    # An inverter held at zero discharge strands its energy: nothing is deliverable once the others reach reserve
    held = _inverter(8.0, 10.0)
    held["battery_rate_max_discharge"] = 0.0
    inverters = [_inverter(8.0, 10.0), held]
    charge, discharge = derive_fleet_power_curves(inverters, 16.0)
    if discharge.get(40, 1.0) != 0.0 or discharge.get(80, 1.0) != 1.0:
        print("ERROR: A held inverter should strand its energy, got {} at 40 and {} at 80".format(discharge.get(40, 1.0), discharge.get(80, 1.0)))
        failed = True

    # The per-battery taper is applied at each inverter's own SoC: charge taper at 100% halves the rate of a full inverter, which is already full so it drops out
    taper = {95: 0.5, 96: 0.5, 97: 0.5, 98: 0.5, 99: 0.5}
    inverters = [_inverter(9.7, 10.0), _inverter(5.0, 10.0)]
    charge, discharge = derive_fleet_power_curves(inverters, 14.7, battery_charge_curve=taper)
    if charge.get(97, 1.0) >= 1.0:
        print("ERROR: The taper should reduce the charge rate while an inverter is in it, got {}".format(charge.get(97, 1.0)))
        failed = True

    # Entries at 1.0 are left out, and an inverter list disagreeing with the aggregate SoC is scaled to it
    inverters = [_inverter(5.0, 10.0), _inverter(5.0, 10.0)]
    charge, discharge = derive_fleet_power_curves(inverters, 10.0)
    if any(abs(v - 1.0) <= 1e-4 for v in charge.values()) or any(abs(v - 1.0) <= 1e-4 for v in discharge.values()):
        print("ERROR: Curves should leave out entries at 1.0")
        failed = True
    uneven = [_inverter(10.0, 10.0), _inverter(2.0, 10.0)]
    base_charge, base_discharge = derive_fleet_power_curves(uneven, 12.0)
    scaled_charge, scaled_discharge = derive_fleet_power_curves(uneven, 6.0)
    if scaled_discharge == base_discharge and scaled_charge == base_charge:
        print("ERROR: A different aggregate SoC should change the derived curves of uneven inverters")
        failed = True

    # No rate, nothing to derive
    dead = [_inverter(5.0, 10.0, rate_kw=0.0), _inverter(5.0, 10.0, rate_kw=0.0)]
    charge, discharge = derive_fleet_power_curves(dead, 10.0)
    if charge is not None or discharge is not None:
        print("ERROR: Inverters with no rate should give no curves")
        failed = True

    return failed


def test_fleet_power_curves_prediction(my_predbat):
    """
    Test the derived fleet curves reach the plan: the Prediction's rate curves are untouched when the option is off or the
    inverters are balanced, and held under what the inverters can deliver when one has run down
    """
    failed = False
    step = PREDICT_STEP
    pv_step = {minute: 0.0 for minute in range(0, my_predbat.forecast_minutes, step)}
    load_step = {minute: 0.1 for minute in range(0, my_predbat.forecast_minutes, step)}
    rate = 2.6 / 60.0

    def fleet(socs, reserves=(0.4, 0.4)):
        """Two inverters of 10 kWh at the given SoCs and reserves"""
        return [SimpleNamespace(soc_kw=soc, soc_max=10.0, reserve=reserve, battery_rate_max_charge=rate, battery_rate_max_discharge=rate) for soc, reserve in zip(socs, reserves)]

    saved = (my_predbat.inverters, my_predbat.soc_kw, my_predbat.soc_max, my_predbat.battery_rate_max_charge, my_predbat.battery_rate_max_discharge, getattr(my_predbat, "fleet_power_curves_enable", False))
    my_predbat.soc_max = 20.0
    my_predbat.battery_rate_max_charge = 2 * rate
    my_predbat.battery_rate_max_discharge = 2 * rate

    def curves(enable, socs, reserves=(0.4, 0.4)):
        """The Prediction's (charge, discharge) rate curves for 10 degrees"""
        my_predbat.inverters = fleet(socs, reserves)
        my_predbat.soc_kw = sum(socs)
        my_predbat.fleet_power_curves_enable = enable
        return Prediction(my_predbat, pv_step, pv_step, load_step, load_step).rate_curves(10)

    off_charge, off_discharge = curves(False, [10.0, 0.4])
    balanced_charge, balanced_discharge = curves(True, [5.0, 5.0])
    plain_charge, plain_discharge = curves(False, [5.0, 5.0])
    # Only the ends differ for a balanced fleet: nothing can be delivered at reserve or taken at full, where the plain curve still shows the rate
    if balanced_charge[5:100] != plain_charge[5:100] or balanced_discharge[5:100] != plain_discharge[5:100]:
        print("ERROR: Balanced inverters should leave the rate curves unchanged between reserve and full")
        failed = True
    uneven_charge, uneven_discharge = curves(True, [10.0, 0.4])
    reserve_charge, reserve_discharge = curves(True, [5.0, 5.0], reserves=(0.4, 5.0))
    if reserve_discharge[30] > rate * 1.01 or reserve_discharge[30] <= 0:
        print("ERROR: With one inverter at its reserve only one inverter's discharge rate should remain at 30%, got {} against {}".format(reserve_discharge[30], rate))
        failed = True
    if uneven_discharge[10] > rate * 1.01:
        print("ERROR: An inverter that is run down today should limit a discharge to the other's rate, got {} against {}".format(uneven_discharge[10], rate))
        failed = True
    # With four hours of charge ahead the fleet is level by the end of it, so the discharge after it is not limited
    saved_windows = (getattr(my_predbat, "charge_window_best", None), my_predbat.minutes_now)
    my_predbat.charge_window_best = [{"start": my_predbat.minutes_now + 60 + 30 * n, "end": my_predbat.minutes_now + 90 + 30 * n} for n in range(8)]
    my_predbat.inverters = fleet([10.0, 0.4])
    my_predbat.soc_kw = 10.4
    my_predbat.fleet_power_curves_enable = True
    window_prediction = Prediction(my_predbat, pv_step, pv_step, load_step, load_step)
    if window_prediction.fleet_stage_ends != [300] or window_prediction.fleet_stage(299) != 0 or window_prediction.fleet_stage(300) != 1:
        print("ERROR: The charge window should end 300 minutes ahead, got {}".format(window_prediction.fleet_stage_ends))
        failed = True
    if window_prediction.rate_curves(10, 0)[1][10] > rate * 1.01 or abs(window_prediction.rate_curves(10, 300)[1][10] - plain_discharge[10]) > 1e-9:
        print("ERROR: The discharge should be limited before the charge window and not after it, got {} and {} against {}".format(window_prediction.rate_curves(10, 0)[1][10], window_prediction.rate_curves(10, 300)[1][10], plain_discharge[10]))
        failed = True
    my_predbat.charge_window_best, my_predbat.minutes_now = saved_windows
    if uneven_charge[75] > rate * 1.01:
        print("ERROR: With one inverter full only one inverter's charge rate should remain at 75%, got {} against {}".format(uneven_charge[75], rate))
        failed = True
    if off_charge != curves(False, [10.0, 0.4])[0] or off_discharge != curves(False, [10.0, 0.4])[1]:
        print("ERROR: The option off should not change the curves")
        failed = True
    if len(uneven_discharge) != len(plain_discharge) or uneven_discharge[101:] != plain_discharge[101:]:
        print("ERROR: The curve's rated rate and temperature cap entries should be kept")
        failed = True

    my_predbat.inverters, my_predbat.soc_kw, my_predbat.soc_max, my_predbat.battery_rate_max_charge, my_predbat.battery_rate_max_discharge, my_predbat.fleet_power_curves_enable = saved
    return failed


def test_fleet_power_curves_log(my_predbat):
    """
    Test the fleet power curve logging: the plain-language description of the limits, the one-time notice that the option is on,
    the per-plan limits line and the notice when the option is on but cannot be used
    """
    failed = False
    if describe_fleet_fractions({}) != "no limit" or describe_fleet_fractions({50: 1.0}) != "no limit":
        print("ERROR: No limit should be described as 'no limit'")
        failed = True
    described = describe_fleet_fractions({0: 0.0, 1: 0.0, 2: 0.0, 5: 0.317, 6: 0.3171, 20: 0.5})
    if described != "0-2% 0.0, 5-6% 0.32, 20% 0.5":
        print("ERROR: Unexpected description of the limits: {}".format(described))
        failed = True

    messages = []
    saved = (my_predbat.log, getattr(my_predbat, "prediction", None), my_predbat.inverters, getattr(my_predbat, "fleet_power_curves_enable", False), getattr(my_predbat, "fleet_power_curves_logged", False))
    my_predbat.log = lambda text: messages.append(text)
    my_predbat.inverters = [SimpleNamespace(), SimpleNamespace()]

    my_predbat.fleet_power_curves_enable = False
    my_predbat.fleet_power_curves_logged = False
    my_predbat.prediction = SimpleNamespace(fleet_charge_fractions={}, fleet_discharge_fractions={})
    my_predbat.log_fleet_power_curves()
    if messages:
        print("ERROR: Nothing should be logged when the option is off, got {}".format(messages))
        failed = True

    my_predbat.fleet_power_curves_enable = True
    saved_sequence = my_predbat.fleet_demand_sequence
    my_predbat.fleet_demand_sequence = [{"inverter_num": 1, "sequence": 0, "weight": 100.0}]
    discharge = {0: 0.0, 1: 0.0}
    my_predbat.prediction = SimpleNamespace(
        fleet_charge_fractions={},
        fleet_discharge_fractions=discharge,
        fleet_soon_minutes=90,
        fleet_cache_stats=[1, 2],
        fleet_build_seconds=0.0012,
        fleet_stage_info=[(0, 0, True, 0.0, {}, discharge), (120, 120, False, 3.5, {}, {})],
    )
    my_predbat.log_fleet_power_curves()
    my_predbat.log_fleet_power_curves()
    notices = [message for message in messages if "enabled for 2 inverters" in message]
    limits = [message for message in messages if "from now: charging starts from the inverters as they are, house drain 0.0 kWh" in message and "charge limit no limit; discharge limit 0-1% 0.0" in message]
    later = [message for message in messages if "after charge windows ending" in message and "up to 120 minutes of charge" in message and "run down to reserve, house drain 3.5 kWh" in message]
    summary = [message for message in messages if "2 stretches" in message and "within 90 minutes" in message and "inverter 1 sequence 0 weight 100" in message and "2 curves built and 1 reused in 1.2 ms" in message]
    if len(notices) != 1 or len(limits) != 2 or len(later) != 2 or len(summary) != 2:
        print("ERROR: Expected one notice and a summary and a line for each stretch each plan run, got {}".format(messages))
        failed = True
    my_predbat.fleet_demand_sequence = saved_sequence

    del messages[:]
    my_predbat.prediction = SimpleNamespace(fleet_charge_fractions=None, fleet_discharge_fractions=None)
    my_predbat.log_fleet_power_curves()
    if len(messages) != 1 or "not in use" not in messages[0]:
        print("ERROR: Expected a not in use notice, got {}".format(messages))
        failed = True

    my_predbat.log, my_predbat.prediction, my_predbat.inverters, my_predbat.fleet_power_curves_enable, my_predbat.fleet_power_curves_logged = saved
    return failed


def test_fleet_demand_sequence(my_predbat):
    """
    Test the demand_discharge_sequence setting and the curves that use it: the validation of the setting, the order the house runs the fleet down
    in, the charge curve for a window that is a long way off, the time to the next window and the cache of derived curves
    """
    failed = False

    entries, warnings = parse_demand_sequence([{"inverter_num": 2, "sequence": 0}, {"inverter_num": 0, "sequence": 1, "weight": 75}], 3)
    if entries != [{"inverter_num": 2, "sequence": 0, "weight": 100.0}, {"inverter_num": 0, "sequence": 1, "weight": 75.0}] or warnings:
        print("ERROR: A valid demand sequence should be kept with a default weight of 100: {} {}".format(entries, warnings))
        failed = True
    entries, warnings = parse_demand_sequence([{"inverter_num": 0, "sequence": 0}, {"inverter_num": 5, "sequence": 0}, {"inverter_num": 1, "sequence": -1}, {"inverter_num": 2, "sequence": 1, "weight": 0}, {"inverter_num": 0, "sequence": 2}, "x"], 3)
    if entries != [{"inverter_num": 0, "sequence": 0, "weight": 100.0}] or len(warnings) != 5:
        print("ERROR: Invalid demand sequence entries should be skipped with a warning each: {} {}".format(entries, warnings))
        failed = True
    if parse_demand_sequence(None, 3) != ([], []) or parse_demand_sequence([], 3) != ([], []) or len(parse_demand_sequence("x", 3)[1]) != 1:
        print("ERROR: An empty demand sequence is not an error and one that is not a list is")
        failed = True

    # Three inverters at 8 kWh, the third supplying the house first and then the first two at 3:1
    inverters = [_inverter(8, 10, rate_kw=3.0), _inverter(8, 10, rate_kw=3.0), _inverter(8, 10, rate_kw=3.0)]
    sequence = [{"inverter_num": 2, "sequence": 0, "weight": 100}, {"inverter_num": 0, "sequence": 1, "weight": 75}, {"inverter_num": 1, "sequence": 1, "weight": 25}]
    for drain, expected in ((0.0, "0-4% 0.0"), (6.0, "0-4% 0.0, 5-44% 0.67"), (10.0, "0-4% 0.0, 5-8% 0.33, 9-46% 0.67")):
        _, discharge = derive_fleet_power_curves(inverters, 24, drain=drain, demand_sequence=sequence)
        if describe_fleet_fractions(discharge) != expected:
            print("ERROR: Draining {} kWh in sequence should give {} but got {}".format(drain, expected, describe_fleet_fractions(discharge)))
            failed = True
    _, without = derive_fleet_power_curves(inverters, 24, drain=6.0)
    _, none_listed = derive_fleet_power_curves(inverters, 24, drain=6.0, demand_sequence=[])
    if without != none_listed or describe_fleet_fractions(without) != "0-4% 0.0":
        print("ERROR: Without a demand sequence the fleet should be left where it is: {}".format(describe_fleet_fractions(without)))
        failed = True

    # A charge window a long way off starts from a fleet that has run down; one that is open or close starts from the state now
    inverters = [_inverter(5, 10, rate_kw=3.0), _inverter(5, 10, rate_kw=3.0), _inverter(8, 10, rate_kw=3.0)]
    for args, expected in (({}, "80-99% 0.67, 100% 0.0"), ({"charge_soon": False}, "100% 0.0"), ({"charge_minutes": 120}, "100% 0.0")):
        charge, _ = derive_fleet_power_curves(inverters, 18, **args)
        if describe_fleet_fractions(charge) != expected:
            print("ERROR: Charge curve for {} should be {} but got {}".format(args, expected, describe_fleet_fractions(charge)))
            failed = True

    windows = [{"start": 600, "end": 700}, {"start": 300, "end": 400}]
    if fleet_charge_opens_in(windows, 200) != 100 or fleet_charge_opens_in(windows, 350) != 0 or fleet_charge_opens_in(windows, 710) is not None or fleet_charge_opens_in(None, 0) is not None:
        print("ERROR: Unexpected time to the next window: {} {} {}".format(fleet_charge_opens_in(windows, 200), fleet_charge_opens_in(windows, 350), fleet_charge_opens_in(windows, 710)))
        failed = True

    cache = {}
    first = fleet_curves_cached(cache, inverters, 18, charge_soon=False)
    if fleet_curves_cached(cache, inverters, 18, charge_soon=False) is not first or len(cache) != 1:
        print("ERROR: The same inputs should give the cached curves")
        failed = True
    if fleet_curves_cached(cache, inverters, 18, charge_soon=True) is first or len(cache) != 2:
        print("ERROR: Different inputs should not share cached curves")
        failed = True
    inverters[0]["soc_kw"] = 6
    if fleet_curves_cached(cache, inverters, 18, charge_soon=False) is first:
        print("ERROR: A change in an inverter's SoC should not give cached curves")
        failed = True
    if first != derive_fleet_power_curves(inverters[:0] + [_inverter(5, 10, rate_kw=3.0), _inverter(5, 10, rate_kw=3.0), _inverter(8, 10, rate_kw=3.0)], 18, charge_soon=False):
        print("ERROR: Cached curves should be those that derive_fleet_power_curves gives")
        failed = True

    # The hits and builds are counted for the log
    stats = [0, 0]
    counted = {}
    fleet_curves_cached(counted, inverters, 18, stats=stats, charge_soon=False)
    fleet_curves_cached(counted, inverters, 18, stats=stats, charge_soon=False)
    fleet_curves_cached(counted, inverters, 18, stats=stats, charge_soon=True)
    if stats != [1, 2]:
        print("ERROR: Expected 1 reused and 2 built curves, got {}".format(stats))
        failed = True
    return failed
