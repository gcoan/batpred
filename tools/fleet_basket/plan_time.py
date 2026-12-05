"""
Time the planner on a real debug dump with fleet_power_curves_enable on or off, in the C++ kernel or the Python engine.

usage (from the coverage/ directory of the tree under test):
    python3 ../tools/fleet_basket/plan_time.py DUMP on|off kernel|python REPEATS OUT.json [MICRO_RUNS]

The dump is loaded once, then the plan is recalculated REPEATS times (calculate_plan with recompute, as a re-plan does) and each
run timed on its own. Then the finished plan is predicted MICRO_RUNS times (default 20) with the option off and on, alternately,
and the median time to build and to run a prediction is reported, which isolates the cost of the curves. Run one at a time on an
otherwise idle machine: the planner uses several threads, so a busy machine makes the times meaningless. The result also says whether the kernel was really active, because an enabled kernel that
cannot load falls back to the Python engine without failing. See README.md.
"""

import json
import os
import runpy
import statistics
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
    micro_runs = sys.argv[6] if len(sys.argv) > 6 else "20"

    def run(test_name, p, debug_file, **kwargs):
        """Replacement for the debug-dump test: load the dump, then time repeated plans"""
        p.load_user_config()
        tsd.load_debug_dump(p, debug_file)
        p.fleet_power_curves_enable = variant == "on"
        for name, value in json.loads(os.environ.get("BASKET_SET", "{}")).items():
            setattr(p, name, value)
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
        # The same finished plan predicted with the option off and on, so the cost of the curves is not mixed up with the optimiser
        # choosing different plans. Prediction() builds the curves, run_prediction() applies them.
        micro = {}
        for option in (False, True, False, True):
            p.fleet_power_curves_enable = option
            init_times = []
            run_times = []
            for _ in range(int(micro_runs)):
                start = time.perf_counter()
                prediction = Prediction(p, pv, pv, load, load)
                init_times.append(time.perf_counter() - start)
                start = time.perf_counter()
                prediction.run_prediction(p.charge_limit_best, p.charge_window_best, p.export_window_best, p.export_limits_best, False, end_record=p.end_record, save="replay")
                run_times.append(time.perf_counter() - start)
            micro["on" if option else "off"] = {"init_ms": round(1000 * statistics.median(init_times), 2), "run_ms": round(1000 * statistics.median(run_times), 2)}
        result = {"variant": variant, "engine": engine, "times_s": times, "kernel": status, "inverters": len(p.inverters), "micro": micro, "charge_windows": len(p.charge_window_best), "export_windows": len(p.export_window_best)}
        with open(out, "w") as handle:
            json.dump(result, handle)
        print("PLAN_TIME_RESULT", json.dumps(result))
        return False

    tsd.run_single_debug = run
    sys.argv = ["unit_test.py", "--debug_file", dump]
    runpy.run_path(os.path.join("..", "apps", "predbat", "unit_test.py"), run_name="__main__")


if __name__ == "__main__":
    main()
