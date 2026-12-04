"""
Plan a real debug dump as it stands and score the plan on the per-inverter model.

usage (from the coverage/ directory of the tree under test):
    python3 ../tools/fleet_basket/plan_check.py DUMP on|off|dump OUT.json

Unlike scenario.py nothing in the dump is replaced: its inverters, states of charge, rates, load and PV are the real ones from
the moment it was taken. "on" and "off" set fleet_power_curves_enable, "dump" keeps the setting the dump was taken with. The plan
is recalculated with the tree's code and scored as scenario.py does: the forced charge and forced export it counted on that the
inverters could not deliver, over the next 24 hours, with no re-plans. Planning the same dump with the option off and on, in
one or more trees, shows what each would have planned from the same real state. basket.py's variants don't apply here; plan_all.py
runs this over many dumps. See README.md.
"""

import json
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "..", "apps", "predbat"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tests.test_single_debug as tsd  # noqa: E402
from prediction import Prediction  # noqa: E402
from scenario import score  # noqa: E402


def main():
    """Plan the dump named on the command line, score the plan and write the result"""
    dump, variant, out = sys.argv[1:4]

    def run(test_name, p, debug_file, **kwargs):
        """Replacement for the debug-dump test: load the dump, plan it and score the plan"""
        p.load_user_config()
        tsd.load_debug_dump(p, debug_file)
        in_dump = bool(getattr(p, "fleet_power_curves_enable", False))
        if variant in ("on", "off"):
            p.fleet_power_curves_enable = variant == "on"
        for name, value in json.loads(os.environ.get("BASKET_SET", "{}")).items():
            setattr(p, name, value)
        p.prediction_kernel_enable = True
        p.plan_debug = False
        p.debug_enable = False
        tsd.rebuild_battery_value_rates(p)
        tsd.rescan_rate_windows(p, verbose=False)
        p.calculate_plan(recompute=True, debug_mode=False)
        pv = p.pv_forecast_minute_step
        load = p.load_minutes_step
        prediction = Prediction(p, pv, pv, load, load)
        prediction.run_prediction(p.charge_limit_best, p.charge_window_best, p.export_window_best, p.export_limits_best, False, end_record=p.end_record, save="best" if (p.set_charge_low_power or p.set_export_low_power) else "replay")
        result = score(p, prediction)
        result.update(
            {
                "variant": variant,
                "option_in_dump": in_dump,
                "minutes_now": p.minutes_now,
                "soc_start": p.soc_kw,
                "soc_max": p.soc_max,
                "inverter_soc": [round(i.soc_kw, 2) for i in p.inverters],
                "inverter_soc_max": [round(i.soc_max, 2) for i in p.inverters],
                "charge_windows": len(p.charge_window_best),
                "export_windows": len(p.export_window_best),
            }
        )
        with open(out, "w") as handle:
            json.dump(result, handle)
        print("PLAN_CHECK_RESULT", json.dumps(result))
        return False

    tsd.run_single_debug = run
    sys.argv = ["unit_test.py", "--debug_file", dump]
    runpy.run_path(os.path.join("..", "apps", "predbat", "unit_test.py"), run_name="__main__")


if __name__ == "__main__":
    main()
