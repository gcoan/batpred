#!/usr/bin/env python3
"""
Run and score the fleet scenario basket.

    python3 tools/fleet_basket/basket.py run   --dump DUMP [--dump DUMP ...] --out DIR [--variant NAME=TREE:on|off ...] [filters]
    python3 tools/fleet_basket/basket.py score --out DIR [--baseline off] [--threshold 0.5]

run plans every combination of tariff, season, fleet and start for each dump, once per variant, and writes one JSON per scenario
into DIR (existing results are kept, so an interrupted run carries on). A variant is a name, the checkout of Predbat to plan with
(a directory holding coverage/ and apps/) and whether fleet_power_curves_enable is on or off. The default compares off and on in
the current checkout. To compare two implementations pass one tree for each, for example
    --variant off=.:off --variant level=../batpred-level:on --variant window=.:on

score reads DIR back and prints the shortfall per scenario, totals per variant, and the scenarios where a variant does worse than
the baseline or the plan still counts on more than the threshold of forced charge or export the inverters cannot deliver.
The environment is passed on to each run, so set whatever your checkout needs to run its tests.
"""

import argparse
import collections
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rates import TARIFFS  # noqa: E402

SEASONS = ["winter", "summer"]
FLEETS = ["home", "pair", "mixed", "big"]
STARTS = ["balanced", "uneven"]


def parse_variant(text):
    """Split NAME=TREE:on|off into (name, tree, on)"""
    name, _, rest = text.partition("=")
    tree, _, state = rest.rpartition(":")
    if not name or not tree or state not in ("on", "off"):
        raise SystemExit("variant must look like NAME=TREE:on or NAME=TREE:off, not {!r}".format(text))
    return name, Path(tree).resolve(), state


def stem(dump):
    """Short name of a dump for result file names"""
    name = Path(dump).name
    for suffix in (".yaml.txt", ".yaml"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name.replace("predbat_debug_", "")


def pick(text, allowed):
    """Comma separated filter, or everything"""
    if not text:
        return list(allowed)
    chosen = text.split(",")
    for item in chosen:
        if item not in allowed:
            raise SystemExit("{!r} is not one of {}".format(item, ", ".join(allowed)))
    return chosen


def run_basket(args):
    """Plan and score every scenario of the basket"""
    variants = [parse_variant(v) for v in (args.variant or ["off=.:off", "on=.:on"])]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = {}
    for item in args.set or []:
        name, _, value = item.partition("=")
        settings[name] = json.loads(value)
    jobs = list(itertools.product(args.dump, pick(args.tariffs, TARIFFS), pick(args.seasons, SEASONS), pick(args.fleets, FLEETS), pick(args.starts, STARTS), variants))

    def run(job):
        dump, tariff, season, fleet, start, (name, tree, state) = job
        result = out / ("__".join([stem(dump), tariff, season, fleet, start, name]) + ".json")
        if result.exists():
            return
        cmd = [sys.executable, str(HERE / "scenario.py"), str(Path(dump).resolve()), tariff, season, fleet, start, state, str(result)]
        env = dict(os.environ, BASKET_SET=json.dumps(settings))
        done = subprocess.run(cmd, cwd=str(tree / "coverage"), capture_output=True, text=True, env=env)
        if not result.exists():
            Path(str(result) + ".err").write_text((done.stdout + done.stderr)[-2000:])

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, jobs))
    print("{} scenarios planned into {} (failures are left as .err files)".format(len(jobs), out))


def total(r):
    """Forced charge plus forced export shortfall of one result"""
    return r["short_charge_kwh"] + r["short_export_kwh"]


def score_basket(args):
    """Print the shortfall per scenario, totals and the scenarios that need a look"""
    rows = collections.defaultdict(dict)
    for path in sorted(Path(args.out).glob("*.json")):
        *key, variant = path.stem.split("__")
        rows[tuple(key)][variant] = json.loads(path.read_text())
    names = []
    for row in rows.values():
        for variant in row:
            if variant not in names:
                names.append(variant)
    base = args.baseline if args.baseline in names else names[0]
    names.remove(base)
    names.insert(0, base)
    rows = {k: v for k, v in rows.items() if all(n in v for n in names)}

    print("shortfall = forced charge plus forced export the plan counted on that the inverters could not deliver, kWh over 24 h (open loop: no replans)")
    print("{:<18}{:<13}{:<8}{:<7}{:<9}".format("dump", "tariff", "season", "fleet", "start") + "".join("{:>9}".format(n) for n in names))
    sums = collections.Counter()
    worse = []
    infeasible = collections.Counter()
    for key in sorted(rows):
        row = rows[key]
        print("{:<18}{:<13}{:<8}{:<7}{:<9}".format(*key) + "".join("{:>9.2f}".format(total(row[n])) for n in names))
        for n in names:
            sums[n, "short"] += total(row[n])
            sums[n, "charge"] += row[n]["short_charge_kwh"]
            sums[n, "export"] += row[n]["short_export_kwh"]
            sums[n, "planned_export"] += row[n]["forced_export_kwh"]
            sums[n, "income"] += row[n]["export_income_at_risk_gbp"]
            if total(row[n]) > args.threshold:
                infeasible[n] += 1
            if n != base and total(row[n]) > total(row[base]) + args.threshold:
                worse.append((key, n, total(row[base]), total(row[n])))

    print()
    print("{:<26}".format("totals over {} scenarios".format(len(rows))) + "".join("{:>10}".format(n) for n in names))
    for label, field, fmt in (
        ("shortfall kWh", "short", "{:>10.1f}"),
        ("  forced charge kWh", "charge", "{:>10.1f}"),
        ("  forced export kWh", "export", "{:>10.1f}"),
        ("forced export planned kWh", "planned_export", "{:>10.0f}"),
        ("export income at risk GBP", "income", "{:>10.2f}"),
    ):
        print("{:<26}".format(label) + "".join(fmt.format(sums[n, field]) for n in names))
    print("{:<26}".format("scenarios over {} kWh".format(args.threshold)) + "".join("{:>10d}".format(infeasible[n]) for n in names))
    print()
    print("scenarios where a variant is worse than {} by more than {} kWh:".format(base, args.threshold))
    for key, n, before, after in worse:
        print("  {}  {}: {:.2f} -> {:.2f}".format("/".join(key), n, before, after))
    if not worse:
        print("  none")


def main():
    """Command line entry point"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="plan and score the scenarios")
    run.add_argument("--dump", action="append", required=True, help="predbat_debug yaml to take load, PV and settings from (repeatable)")
    run.add_argument("--out", required=True, help="directory for the results")
    run.add_argument("--variant", action="append", help="NAME=TREE:on|off (repeatable)")
    run.add_argument("--jobs", type=int, default=2, help="scenarios planned at once")
    run.add_argument("--tariffs", help="comma separated subset of: " + ", ".join(TARIFFS))
    run.add_argument("--seasons", help="comma separated subset of: " + ", ".join(SEASONS))
    run.add_argument("--fleets", help="comma separated subset of: " + ", ".join(FLEETS))
    run.add_argument("--starts", help="comma separated subset of: " + ", ".join(STARTS))
    run.add_argument("--set", action="append", help="NAME=JSON-VALUE: a Predbat setting to override in every scenario, for example set_charge_low_power=true or best_soc_max=15 (repeatable)")
    run.set_defaults(func=run_basket)
    score = sub.add_parser("score", help="summarise the results")
    score.add_argument("--out", required=True)
    score.add_argument("--baseline", default="off", help="variant the others are compared with")
    score.add_argument("--threshold", type=float, default=0.5, help="kWh of shortfall that counts as a problem")
    score.set_defaults(func=score_basket)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
