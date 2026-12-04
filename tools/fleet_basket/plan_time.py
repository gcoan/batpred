"""
Time the planner on a real debug dump with fleet_power_curves_enable on or off, in the C++ kernel or the Python engine.

usage (from the coverage/ directory of the tree under test):
    python3 ../tools/fleet_basket/plan_time.py DUMP on|off kernel|python REPEATS OUT.json

The dump is loaded once, then the plan is recalculated REPEATS times (calculate_plan with recompute, as a re-plan does) and each
run timed on its own. Run the variants one at a time on an otherwise idle machine: the planner uses several threads, so a busy
machine makes the times meaningless. The result also says whether the kernel was really active, because an enabled kernel that
cannot load falls back to the Python engine without failing. See README.md.
"""

import json
import os
import runpy
import sys
import time

sys.path.insert(0, os.path.join(os.getcwd(), "..", "apps", "predbat"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tests.test_single_debug as tsd  # noqa: E402
from prediction import Prediction  # noqa: E402
from prediction_kernel import kernel_status_summary  # noqa: E402


def main():
    """Time the plan for the dump and variant named on the command line"""
    dump, variant, engine, repeats, out = sys.argv[1:6]

    def run(test_name, p, debug_file, **kwargs):
        """Replacement for the debug-dump test: load the dump, then time repeated plans"""
        p.load_user_config()
        tsd.load_debug_dump(p, debug_file)
        p.fleet_power_curves_enable = variant == "on"
        p.prediction_kernel_enable = engine == "kernel"
        p.plan_debug = False
        p.debug_enable = False
        tsd.rebuild_battery_value_rates(p)
        tsd.rescan_rate_windows(p, verbose=False)
        times = []
        for _ in range(int(repeats)):
            start = time.perf_counter()
            p.calculate_plan(recompute=True, debug_mode=False)
            times.append(round(time.perf_counter() - start, 2))
        pv = p.pv_forecast_minute_step
        load = p.load_minutes_step
        status, _warning = kernel_status_summary(Prediction(p, pv, pv, load, load))
        result = {"variant": variant, "engine": engine, "times_s": times, "kernel": status, "inverters": len(p.inverters), "charge_windows": len(p.charge_window_best), "export_windows": len(p.export_window_best)}
        with open(out, "w") as handle:
            json.dump(result, handle)
        print("PLAN_TIME_RESULT", json.dumps(result))
        return False

    tsd.run_single_debug = run
    sys.argv = ["unit_test.py", "--debug_file", dump]
    runpy.run_path(os.path.join("..", "apps", "predbat", "unit_test.py"), run_name="__main__")


if __name__ == "__main__":
    main()
