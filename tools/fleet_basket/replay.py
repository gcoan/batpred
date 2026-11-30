#!/usr/bin/env python3
"""
Run and score closed-loop replays of real days, one per variant.

    python3 tools/fleet_basket/replay.py run   --yaml DEBUG_YAML [--yaml ...] --log PREDBAT_LOG --until HH:MM --out DIR [--variant NAME=TREE:on|off ...]
    python3 tools/fleet_basket/replay.py score --out DIR [--soc-value PENCE]

run replays each debug yaml forwards through the log (see replay_run.py), once per variant, and writes a JSON record per day and
variant into DIR. Variants are as for basket.py: NAME=TREE:on|off, where TREE is a checkout of Predbat and on/off sets
fleet_power_curves_enable. The log may be several rotated logs joined into one, oldest first (tools/triage_replay.py does this).

score prints, per day and variant: the grid cost less export income in pounds, the fleet state of charge at the end, the cost
adjusted for the energy left in the battery (valued at --soc-value pence per kWh, default the Cosy cheap rate), and the forced
charge and export the plan asked of the inverters that they could not deliver (kWh / number of 5-minute steps affected). The cost
is only meaningful alongside the shortfall: a plan the inverters cannot deliver is not the plan that was paid for.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from basket import parse_variant, stem  # noqa: E402


def run_replays(args):
    """Replay every day for every variant"""
    variants = [parse_variant(v) for v in (args.variant or ["off=.:off", "on=.:on"])]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(y, v) for y in args.yaml for v in variants]

    def run(job):
        yaml_file, (name, tree, state) = job
        result = out / "{}__{}.json".format(stem(yaml_file), name)
        if result.exists():
            return
        flag = "fleet_power_curves_enable=" + ("True" if state == "on" else "False")
        cmd = [sys.executable, str(HERE / "replay_run.py"), str(Path(yaml_file).resolve()), str(Path(args.log).resolve()), args.until, str(result), flag]
        done = subprocess.run(cmd, cwd=str(tree / "coverage"), capture_output=True, text=True)
        Path(str(result) + ".out").write_text((done.stdout + done.stderr)[-3000:])
        print("done", stem(yaml_file), name, flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, jobs))


def score_replays(args):
    """Summarise the replays"""
    found = {}
    names = []
    for path in sorted(Path(args.out).glob("*.json")):
        day, name = path.stem.rsplit("__", 1)
        found.setdefault(day, {})[name] = json.loads(path.read_text())
        if name not in names:
            names.append(name)
    print("closed-loop replay, battery energy valued at {}p/kWh; cost = grid cost less export income in pounds (lower is better)".format(args.soc_value))
    print("s = kWh of forced charge or export the plan asked of the inverters that they could not deliver / 5-minute steps affected")
    print("{:<18}".format("day") + "".join(" | {:>32}".format(n + " cost/endSoC/adj") for n in names))
    totals = dict.fromkeys(names, 0.0)
    for day in sorted(found):
        cells = []
        for name in names:
            record = found[day].get(name)
            if record is None:
                cells.append("-")
                continue
            cost = sum(x["cost"] for x in record) / 100.0
            end = record[-1]["soc"] if record else 0
            adjusted = cost - end * args.soc_value / 100.0
            short = sum(x.get("short", 0) for x in record if x.get("forced"))
            events = sum(1 for x in record if x.get("short", 0) > 0.02 and x.get("forced"))
            totals[name] += adjusted
            cells.append("{:6.2f} {:5.1f} {:7.2f} s{:4.1f}/{:2d}".format(cost, end, adjusted, short, events))
        print("{:<18}".format(day) + "".join(" | {:>32}".format(c) for c in cells))
    print("adjusted total: " + "  ".join("{} {:.2f}".format(n, totals[n]) for n in names))


def main():
    """Command line entry point"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="replay the days")
    run.add_argument("--yaml", action="append", required=True, help="predbat_debug yaml to start from (repeatable)")
    run.add_argument("--log", required=True, help="predbat.log covering the time after each yaml")
    run.add_argument("--until", required=True, help="HH:MM to replay up to")
    run.add_argument("--out", required=True)
    run.add_argument("--variant", action="append", help="NAME=TREE:on|off (repeatable)")
    run.add_argument("--jobs", type=int, default=2)
    run.set_defaults(func=run_replays)
    score = sub.add_parser("score", help="summarise the replays")
    score.add_argument("--out", required=True)
    score.add_argument("--soc-value", type=float, default=14.13, help="pence per kWh the energy left in the battery is worth")
    score.set_defaults(func=score_replays)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
