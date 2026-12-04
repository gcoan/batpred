#!/usr/bin/env python3
"""
Plan many real debug dumps with each variant and compare the plans' deliverability, grouped by what was running live.

    python3 tools/fleet_basket/plan_all.py run   --dump DUMP [--dump DUMP ...] --out DIR [--variant NAME=TREE:on|off ...] [--jobs N]
    python3 tools/fleet_basket/plan_all.py score --out DIR [--block NAME=YYYYMMDD-HHMM ...] [--baseline off] [--threshold 0.5]

run plans each dump with plan_check.py once per variant (variants as for basket.py) and writes one JSON per dump and variant into
DIR, keeping existing results. Every variant plans from the same real state, so the comparison does not depend on what each day
did. score sums the shortfall (forced charge and forced export the plan counted on that the inverters could not deliver) per
variant, overall and for each block. A block is a period of live running, named by the dump timestamp it starts at, for example
    --block level=20261129-1825 --block window=20261130-0930 --block off=20261202-0000
and is only a label here: it shows the plans made while a variant was live next to what the other variants would have planned.
The shortfall is open loop (no re-plans), so it overstates what a live system would see. See README.md.
"""

import argparse
import collections
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from basket import parse_variant, stem  # noqa: E402


def run_plans(args):
    """Plan every dump with every variant"""
    variants = [parse_variant(v) for v in (args.variant or ["off=.:off", "on=.:on"])]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = {}
    for item in args.set or []:
        name, _, value = item.partition("=")
        settings[name] = json.loads(value)
    jobs = [(dump, variant) for dump in args.dump for variant in variants]

    def run(job):
        dump, (name, tree, state) = job
        result = out / "{}__{}.json".format(stem(dump), name)
        if result.exists():
            return
        cmd = [sys.executable, str(HERE / "plan_check.py"), str(Path(dump).resolve()), state, str(result)]
        done = subprocess.run(cmd, cwd=str(tree / "coverage"), capture_output=True, text=True, env=dict(os.environ, BASKET_SET=json.dumps(settings)))
        if not result.exists():
            Path(str(result) + ".err").write_text((done.stdout + done.stderr)[-2000:])

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, jobs))
    print("{} plans made into {} (failures are left as .err files)".format(len(jobs), out))


def total(result):
    """Forced charge plus forced export shortfall of one result"""
    return result["short_charge_kwh"] + result["short_export_kwh"]


def score_plans(args):
    """Print the shortfall per dump, and totals per variant overall and per block"""
    rows = collections.defaultdict(dict)
    for path in sorted(Path(args.out).glob("*.json")):
        day, variant = path.stem.rsplit("__", 1)
        rows[day][variant] = json.loads(path.read_text())
    names = []
    for row in rows.values():
        for variant in row:
            if variant not in names:
                names.append(variant)
    base = args.baseline if args.baseline in names else names[0]
    names.remove(base)
    names.insert(0, base)
    rows = {k: v for k, v in rows.items() if all(n in v for n in names)}
    blocks = []
    for item in args.block or []:
        name, _, start = item.partition("=")
        blocks.append((start, name))
    blocks.sort()

    def block_of(day):
        """Name of the block live when the dump was taken"""
        current = "before"
        for start, name in blocks:
            if day >= start:
                current = name
        return current

    print("shortfall = forced charge + forced export the plan counted on that the inverters could not deliver, kWh over 24 h from the dump (open loop)")
    print("{:<16}{:<8}".format("dump", "live") + "".join("{:>9}".format(n) for n in names) + "   per-inverter SoC kWh")
    sums = collections.defaultdict(collections.Counter)
    counts = collections.Counter()
    for day in sorted(rows):
        row = rows[day]
        block = block_of(day)
        counts[block] += 1
        print("{:<16}{:<8}".format(day[:13], block) + "".join("{:>9.2f}".format(total(row[n])) for n in names) + "   " + "/".join("{:.1f}".format(x) for x in row[base].get("inverter_soc", [])))
        for n in names:
            for key, scope in (("short", total(row[n])), ("charge", row[n]["short_charge_kwh"]), ("export", row[n]["short_export_kwh"]), ("planned_export", row[n]["forced_export_kwh"])):
                sums[block + "/" + n][key] += scope
                sums["all/" + n][key] += scope
            if total(row[n]) > args.threshold:
                sums[block + "/" + n]["over"] += 1
                sums["all/" + n]["over"] += 1
    print()
    for block in [b for _, b in blocks] + (["before"] if counts["before"] else []) + ["all"]:
        count = len(rows) if block == "all" else counts[block]
        if not count:
            continue
        print("{} ({} dumps)".format(block, count))
        print("  {:<24}".format("") + "".join("{:>10}".format(n) for n in names))
        for label, key, fmt in (("shortfall kWh", "short", "{:>10.1f}"), ("  forced charge", "charge", "{:>10.1f}"), ("  forced export", "export", "{:>10.1f}"), ("export planned kWh", "planned_export", "{:>10.0f}"), ("dumps over {} kWh".format(args.threshold), "over", "{:>10.0f}")):
            print("  {:<24}".format(label) + "".join(fmt.format(sums[block + "/" + n][key]) for n in names))


def main():
    """Command line entry point"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="plan the dumps")
    run.add_argument("--dump", action="append", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--variant", action="append", help="NAME=TREE:on|off (repeatable)")
    run.add_argument("--set", action="append", help="NAME=JSON-VALUE: a Predbat setting to override for every dump (repeatable), as for basket.py")
    run.add_argument("--jobs", type=int, default=3)
    run.set_defaults(func=run_plans)
    score = sub.add_parser("score", help="compare the plans")
    score.add_argument("--out", required=True)
    score.add_argument("--block", action="append", help="NAME=YYYYMMDD-HHMM the live period starts at (repeatable)")
    score.add_argument("--baseline", default="off")
    score.add_argument("--threshold", type=float, default=0.5)
    score.set_defaults(func=score_plans)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
