#!/usr/bin/env python3
"""Unit tests for the fleet scenario basket tool: the per-inverter model, the tariff shapes and the variant parser."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "fleet_basket"))

import inverter_model  # noqa: E402
from basket import parse_variant, stem  # noqa: E402
from rates import TARIFFS  # noqa: E402

failed = 0


def check(name, condition):
    """Report one check and count failures"""
    global failed
    if not condition:
        failed += 1
    print("{} {}".format("ok  " if condition else "FAIL", name))


def close(a, b):
    """True when two numbers agree to a thousandth"""
    return abs(a - b) < 0.001


def test_forced_export_by_rate():
    """A forced export is shared by rate, and an inverter at reserve delivers nothing"""
    soc, short = inverter_model.move_soc(-1.0, [5.0, 5.0], [10, 10], [0.4, 0.4], [0.5, 0.5], [0.5, 0.5], 5, 0.95, 0.95, True)
    check("forced export splits evenly between equal inverters", close(soc[0], soc[1]) and short == 0.0)
    soc, short = inverter_model.move_soc(-1.0, [0.4, 5.0], [10, 10], [0.4, 0.4], [0.05, 0.05], [0.05, 0.05], 5, 1.0, 1.0, True)
    check("inverter at reserve gives nothing, the other is held to its rate", close(soc[0], 0.4) and close(soc[1], 4.75) and close(short, 0.75))


def test_rate_limit_shortfall():
    """A request beyond the inverters' rates is reported as a shortfall"""
    soc, short = inverter_model.move_soc(-1.0, [5.0, 5.0], [10, 10], [0.4, 0.4], [0.05, 0.05], [0.05, 0.05], 5, 1.0, 1.0, True)
    check("0.5 kWh of rate limit leaves 0.5 kWh short", close(short, 0.5) and close(sum(soc), 9.5))


def test_charge_full_inverter():
    """A full inverter stops taking charge and the shortfall is reported"""
    soc, short = inverter_model.move_soc(0.4, [10.0, 5.0], [10, 10], [0.4, 0.4], [0.05, 0.05], [0.05, 0.05], 5, 1.0, 1.0, True)
    check("a full inverter takes nothing and the other is held to its rate", close(soc[0], 10.0) and close(soc[1], 5.25) and close(short, 0.15))


def test_passive_order():
    """Passive discharge with three inverters drains the third first, then the others 75 and 25"""
    soc, short = inverter_model.move_soc(-1.0, [5.0, 5.0, 5.0], [10] * 3, [0.4] * 3, [0.1] * 3, [0.1] * 3, 5, 1.0, 1.0, False)
    check("third inverter drains first up to its rate, the others share the rest", close(soc[2], 4.5) and close(soc[0], 4.625) and close(soc[1], 4.875) and short == 0.0)
    soc, short = inverter_model.move_soc(-0.8, [5.0, 5.0, 0.4], [10] * 3, [0.4] * 3, [1.0] * 3, [1.0] * 3, 5, 1.0, 1.0, False)
    check("with the third at reserve the first two share 75 and 25", close(soc[0], 4.4) and close(soc[1], 4.8) and close(soc[2], 0.4) and short == 0.0)


def test_fit_total():
    """Putting the model back on the plan's total keeps every inverter within its capacity and reserve"""
    soc = inverter_model.fit_total([9.5, 5.0, 8.19], [9.5, 10, 8.19], [0.4] * 3, 24.0)
    check("a full inverter is not pushed above its capacity", soc[0] <= 9.5 + 1e-9 and soc[2] <= 8.19 + 1e-9 and close(sum(soc), 24.0))
    soc = inverter_model.fit_total([5.0, 0.4, 3.0], [10] * 3, [0.4] * 3, 4.0)
    check("an inverter at its reserve is not taken below it", soc[1] >= 0.4 - 1e-9 and close(sum(soc), 4.0))
    soc = inverter_model.fit_total([5.0, 5.0], [10, 10], [0.4, 0.4], 100.0)
    check("a total beyond the capacity stops at full", close(sum(soc), 20.0))


def test_tariffs_and_parser():
    """Every tariff has 48 half-hourly rates and variants parse"""
    check("every tariff is 48 slots", all(len(imp) == 48 and len(exp) == 48 for imp, exp in TARIFFS.values()))
    check("variant parses", parse_variant("window=../tree:on")[0] == "window" and parse_variant("a=.:off")[2] == "off")
    check("dump stem", stem("/x/predbat_debug_20261127-133000.yaml.txt") == "20261127-133000")


test_forced_export_by_rate()
test_rate_limit_shortfall()
test_charge_full_inverter()
test_passive_order()
test_fit_total()
test_tariffs_and_parser()
sys.exit(1 if failed else 0)
