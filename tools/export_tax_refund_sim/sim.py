# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
"""
Simulate the export tax refund (metric_battery_export_tax_refund, issue #6735) over 48 hours of Dutch-style scenarios.

usage (from the coverage/ directory, with its venv active):
    python3 ../tools/export_tax_refund_sim/sim.py --out /tmp/refund_sim

Each scenario fixes the charge and export windows by hand, so it tests the prediction engine's refund accounting
and not the planner. Every scenario runs through the Python engine with the refund off and on, and through the C++
kernel with it on. The tool then checks, step by step:

- the stored grid and PV parts add up to the battery's SoC and never go negative
- a step's refund never exceeds what went to the grid, and is only paid while the battery is discharging
- the refund off and on give the same flows (the refund is accounting, not control, while the windows are fixed)
- the cost difference is exactly the rate times the refunded kWh
- the kernel's cost matches the Python engine's
- an independent re-count of the refund from the engine's per-step outputs agrees with the engine
- the stored grid part only grows inside a charge window (surplus PV charging is never grid charge)

It writes report.html (charts and a step table per scenario) and one CSV per scenario to --out, and exits non-zero
when a check fails.
"""

import argparse
import csv
import json
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.join(os.getcwd(), "..", "apps", "predbat"))

from const import PV_SCENARIO_NOMINAL  # noqa: E402
from prediction import Prediction  # noqa: E402
from unit_test import create_predbat  # noqa: E402
from tests.test_infra import reset_inverter  # noqa: E402
from utils import unpack_export_limit  # noqa: E402

STEP = 5
HOURS = 48
TAX = 10.65  # Dutch energy tax per kWh including VAT, 2027 (the refund rate)
MARKUP = 2.0  # supplier markup per kWh before VAT
VAT = 1.21

# Hourly day-ahead prices (c/kWh) for one day, repeated for the second
SPOT = {
    "winter": [8, 7, 7, 7, 8, 9, 13, 16, 15, 12, 10, 9, 8, 7, 8, 11, 18, 24, 26, 25, 21, 16, 12, 10],
    "summer": [9, 8, 8, 8, 9, 11, 12, 10, 6, 3, 1, -1, -3, -2, 0, 4, 9, 16, 22, 24, 20, 15, 12, 10],
}


def pv_profile(peak_kw, sunrise, sunset):
    """Hourly PV (kW) as a half sine between sunrise and sunset"""
    import math

    out = []
    for hour in range(24):
        mid = hour + 0.5
        out.append(round(peak_kw * math.sin(math.pi * (mid - sunrise) / (sunset - sunrise)), 3) if sunrise < mid < sunset else 0.0)
    return out


def load_profile(base, morning, evening):
    """Hourly house load (kW): base, a 07-09 morning bump and a 17-22 evening bump"""
    return [base + (morning if 7 <= hour < 9 else 0.0) + (evening if 17 <= hour < 22 else 0.0) for hour in range(24)]


# name -> scenario. Times are hours from midnight on day 1 (24+ is day 2). charge: (start, end, target kWh); export: (start, end)
SCENARIOS = {
    "winter_night_charge": {
        "title": "Winter: grid charge at night, export at the evening peak",
        "story": "Low PV. The battery starts with 3 kWh counted as PV (no seed), charges from the grid 02:00-05:00 to full, covers the morning, and exports 18:00-20:00 into the price peak. Only grid energy that is exported earns the refund; the house's use of the battery does not.",
        "season": "winter",
        "soc": 3.0,
        "seed": None,
        "pv": pv_profile(1.0, 8.5, 16.5),
        "load": load_profile(0.4, 0.8, 0.8),
        "charge": [(2, 5, 10.0), (26, 29, 10.0)],
        "export": [(18, 20), (42, 44)],
    },
    "summer_mixed_charge": {
        "title": "Summer: PV and grid charge together at negative midday prices",
        "story": "Strong PV. A charge window 11:00-14:00 runs while the sun is up and prices are negative, so the battery fills from PV and grid together; only the import beyond the house's needs counts as grid. Export 18:00-21:00.",
        "season": "summer",
        "soc": 2.0,
        "seed": None,
        "pv": pv_profile(4.5, 5.5, 21.5),
        "load": load_profile(0.35, 0.6, 0.7),
        "charge": [(11, 14, 10.0), (35, 38, 10.0)],
        "export": [(18, 21), (42, 45)],
    },
    "export_with_house_load": {
        "title": "Export with a heavy evening house load",
        "story": "The house draws about 2 kW while the battery exports. The battery's output first covers the house (from its PV part) and only the rest is exported, from the grid part first. The refund follows the export to the grid, not the battery's total output.",
        "season": "winter",
        "soc": 4.0,
        "seed": 0.5,
        "pv": pv_profile(1.2, 8.5, 16.5),
        "load": load_profile(0.5, 1.0, 1.6),
        "charge": [(1, 5, 10.0), (25, 29, 10.0)],
        "export": [(17, 21), (41, 45)],
    },
    "seeded_start_no_charge": {
        "title": "Seeded start, no grid charging",
        "story": "The battery starts 8 kWh full and the replay says 60% of that is grid energy. There is no grid charge; PV and the house move the battery and an evening export uses up the grid part. Once the grid part is gone, further export earns nothing.",
        "season": "summer",
        "soc": 8.0,
        "seed": 0.6,
        "pv": pv_profile(3.0, 5.5, 21.5),
        "load": load_profile(0.4, 0.6, 0.9),
        "charge": [],
        "export": [(19, 22), (43, 46)],
    },
    "surplus_pv_only": {
        "title": "Surplus PV only: no grid charge, so no refund",
        "story": "Sunny days with no charge windows: the battery fills from surplus PV alone and exports in the evening. Predbat's ECO model shows a small import while an AC-coupled inverter charges from surplus PV (its conversion loss), but that is not grid energy reaching the battery, so the grid part must stay at zero and nothing is refunded.",
        "season": "summer",
        "soc": 1.0,
        "seed": None,
        "pv": pv_profile(4.5, 5.5, 21.5),
        "load": load_profile(0.35, 0.6, 0.7),
        "charge": [],
        "export": [(19, 22), (43, 46)],
        "expect_refund_kwh": 0.0,
    },
}


def setup(my_predbat, scenario, refund):
    """Configure my_predbat for a scenario, returns (pv_step, load_step, charge_limit, charge_window, export_window, export_limits)"""
    reset_inverter(my_predbat)
    my_predbat.minutes_now = 0
    my_predbat.now_utc = my_predbat.midnight_utc
    my_predbat.forecast_minutes = HOURS * 60
    my_predbat.soc_max = 10.0
    my_predbat.soc_kw = scenario["soc"]
    my_predbat.reserve = 0.5
    my_predbat.best_soc_min = 0.0
    my_predbat.best_soc_keep = 0.0
    my_predbat.inverter_loss = 0.96
    my_predbat.battery_loss = 0.97
    my_predbat.battery_loss_discharge = 0.97
    my_predbat.inverter_limit = 6.0 / 60.0
    my_predbat.export_limit = 6.0 / 60.0
    for attr in ("battery_rate_max_charge", "battery_rate_max_discharge", "battery_rate_max_export", "battery_rate_max_charge_dc", "charge_rate_now", "discharge_rate_now"):
        setattr(my_predbat, attr, 5.0 / 60.0)
    my_predbat.battery_rate_max_scaling = 1.0
    my_predbat.battery_rate_max_scaling_discharge = 1.0
    my_predbat.battery_rate_min = 0.0
    my_predbat.battery_charge_power_curve = {}
    my_predbat.battery_discharge_power_curve = {}
    my_predbat.inverter_hybrid = False
    my_predbat.inverter_can_charge_during_export = True
    my_predbat.set_charge_freeze = False
    my_predbat.set_reserve_enable = False
    my_predbat.set_export_freeze = False
    my_predbat.set_discharge_during_charge = True
    my_predbat.num_cars = 0
    my_predbat.car_energy_reported_load = True
    my_predbat.iboost_enable = False
    my_predbat.carbon_enable = False
    my_predbat.export_budget_mode = 0
    my_predbat.export_budget_seed = None
    my_predbat.metric_battery_export_tax_refund = refund
    my_predbat.export_tax_refund_seed = scenario["seed"]
    spot = SPOT[scenario["season"]]
    for minute in range(my_predbat.forecast_minutes + STEP):
        price = spot[(minute // 60) % 24]
        my_predbat.rate_import[minute] = round((price + MARKUP) * VAT + TAX, 2)
        my_predbat.rate_export[minute] = float(price)
    my_predbat.rate_scan(my_predbat.rate_import, print=False)
    my_predbat.rate_scan_export(my_predbat.rate_export, print=False)
    pv_step = {}
    load_step = {}
    for minute in range(0, my_predbat.forecast_minutes, STEP):
        hour = (minute // 60) % 24
        pv_step[minute] = scenario["pv"][hour] * STEP / 60.0
        load_step[minute] = scenario["load"][hour] * STEP / 60.0
    charge_window = [{"start": start * 60, "end": end * 60, "average": my_predbat.rate_import[start * 60]} for start, end, _ in scenario["charge"]]
    charge_limit = [target for _, _, target in scenario["charge"]]
    export_window = [{"start": start * 60, "end": end * 60, "average": my_predbat.rate_export[start * 60]} for start, end in scenario["export"]]
    export_limits = [unpack_export_limit(0.0) for _ in scenario["export"]]
    return pv_step, load_step, charge_limit, charge_window, export_window, export_limits


def run(my_predbat, scenario, refund, kernel=False):
    """Run one scenario through one engine, returns (result tuple, prediction, pv_step, load_step)"""
    pv_step, load_step, charge_limit, charge_window, export_window, export_limits = setup(my_predbat, scenario, refund)
    my_predbat.prediction_kernel_enable = kernel
    prediction = Prediction(my_predbat, pv_step, pv_step, load_step, load_step, pv_step, load_step)
    result = prediction.run_prediction(charge_limit, charge_window, export_window, export_limits, PV_SCENARIO_NOMINAL, my_predbat.forecast_minutes, save=None if kernel else "best", cache=False)
    return result, prediction, pv_step, load_step


def steps_table(my_predbat, prediction, pv_step, load_step):
    """Per-step rows from a saved Python run"""
    rows = []
    for minute in range(0, my_predbat.forecast_minutes, STEP):
        stamp = (my_predbat.midnight_utc + timedelta(minutes=minute)).strftime("%Y-%m-%dT%H:%M:%S%z")
        grid_part, pv_part, refund_kwh = prediction.predict_export_tax_refund.get(minute, (0.0, 0.0, 0.0))
        rows.append(
            {
                "minute": minute,
                "time": "D{} {:02d}:{:02d}".format(minute // 1440 + 1, (minute // 60) % 24, minute % 60),
                "pv_kwh": round(pv_step[minute], 4),
                "load_kwh": round(load_step[minute], 4),
                "battery_kw": prediction.predict_battery_power.get(stamp, 0.0),
                "grid_kw": prediction.predict_grid_power.get(stamp, 0.0),
                "soc_before": prediction.predict_soc.get(minute, 0.0),
                "soc_after": prediction.predict_soc.get(minute + STEP, prediction.predict_soc.get(minute, 0.0)),
                "grid_part": grid_part,
                "pv_part": pv_part,
                "refund_kwh": refund_kwh,
                "import_rate": my_predbat.rate_import[minute],
                "export_rate": my_predbat.rate_export[minute],
            }
        )
    return rows


def recount(rows, inverter_loss, battery_loss, battery_loss_discharge, seed_grid, windows):
    """Re-count the refund from the engine's per-step outputs with the rules written out plainly, returns total kWh.

    Grid charge is the import beyond what the house needs after PV, in a charge window only; the battery's output serves the house first
    (after PV) and the rest is export, which takes stored grid energy first. Losses as configured.
    """
    soc = rows[0]["soc_before"]
    grid = soc * seed_grid if seed_grid else 0.0
    pv = soc - grid
    total = 0.0
    for row in rows:
        delta = row["soc_after"] - row["soc_before"]
        net_load = max(row["load_kwh"] - row["pv_kwh"], 0.0)
        imported = max(row["grid_kw"], 0.0) * STEP / 60.0
        exported = max(-row["grid_kw"], 0.0) * STEP / 60.0
        in_window = any(start <= row["minute"] < end for start, end in windows)
        if delta > 0:
            charge_dc = delta / battery_loss
            grid_dc = min(max(imported - net_load, 0.0) * inverter_loss, charge_dc) if in_window else 0.0
            share = grid_dc / charge_dc if charge_dc > 0 else 0.0
            grid += delta * share
            pv += delta * (1.0 - share)
        elif delta < 0:
            out_ac = -delta * battery_loss_discharge * inverter_loss
            house_ac = min(out_ac, net_load)
            export_stored = (out_ac - house_ac) / (battery_loss_discharge * inverter_loss)
            house_stored = -delta - export_stored
            from_grid = min(grid, export_stored)
            grid -= from_grid
            pv = max(pv - (export_stored - from_grid), 0.0)
            from_pv = min(pv, house_stored)
            pv -= from_pv
            grid = max(grid - (house_stored - from_pv), 0.0)
            total += min(from_grid * battery_loss_discharge * inverter_loss, exported)
        parts = grid + pv
        if parts > 0:
            grid *= row["soc_after"] / parts
            pv *= row["soc_after"] / parts
    return total


def check_scenario(name, scenario, my_predbat):
    """Run one scenario through every engine and check it, returns (summary, rows, failures)"""
    failures = []
    off, pred_off, _, _ = run(my_predbat, scenario, 0.0)
    rows_off = steps_table(my_predbat, pred_off, *run(my_predbat, scenario, 0.0)[2:])
    on, pred_on, pv_step, load_step = run(my_predbat, scenario, TAX)
    rows = steps_table(my_predbat, pred_on, pv_step, load_step)
    kernel, _, _, _ = run(my_predbat, scenario, TAX, kernel=True)
    refund_kwh = pred_on.export_tax_refund_planned_kwh
    for row, row_off in zip(rows, rows_off):
        parts = row["grid_part"] + row["pv_part"]
        if abs(parts - row["soc_after"]) > 2e-3 or row["grid_part"] < -1e-9 or row["pv_part"] < -1e-9:
            failures.append("{} parts {} + {} != soc {}".format(row["time"], row["grid_part"], row["pv_part"], row["soc_after"]))
        exported = max(-row["grid_kw"], 0.0) * STEP / 60.0
        if row["refund_kwh"] > exported + 2e-3:
            failures.append("{} refund {} above export {}".format(row["time"], row["refund_kwh"], exported))
        if row["refund_kwh"] > 0 and row["battery_kw"] <= 0:
            failures.append("{} refund {} while the battery was not discharging".format(row["time"], row["refund_kwh"]))
        if (row["battery_kw"], row["grid_kw"], row["soc_after"]) != (row_off["battery_kw"], row_off["grid_kw"], row_off["soc_after"]):
            failures.append("{} flows differ with the refund on".format(row["time"]))
    windows = [(start * 60, end * 60) for start, end, _ in scenario["charge"]]
    prev_grid = scenario["soc"] * (scenario["seed"] or 0.0)
    for row in rows:
        if row["grid_part"] > prev_grid + 1e-4 and not any(start <= row["minute"] < end for start, end in windows):
            failures.append("{} grid part rose {:.4f} -> {:.4f} outside a charge window".format(row["time"], prev_grid, row["grid_part"]))
        prev_grid = row["grid_part"]
    if "expect_refund_kwh" in scenario and abs(refund_kwh - scenario["expect_refund_kwh"]) > 1e-6:
        failures.append("refund {:.4f} kWh, expected {:.4f} kWh".format(refund_kwh, scenario["expect_refund_kwh"]))
    expected_saving = TAX * refund_kwh
    if abs((off[0] - on[0]) - expected_saving) > 0.01:
        failures.append("cost difference {:.4f} is not rate x refund {:.4f}".format(off[0] - on[0], expected_saving))
    if abs(kernel[0] - on[0]) > 1e-3:
        failures.append("kernel cost {} differs from Python {}".format(kernel[0], on[0]))
    recounted = recount(rows, my_predbat.inverter_loss, my_predbat.battery_loss, my_predbat.battery_loss_discharge, scenario["seed"], [(start * 60, end * 60) for start, end, _ in scenario["charge"]])
    if abs(recounted - refund_kwh) > max(0.02, 0.01 * refund_kwh):
        failures.append("independent re-count {:.4f} kWh differs from the engine's {:.4f} kWh".format(recounted, refund_kwh))
    grid_charged = sum(max(row["grid_part"] - prev, 0.0) for prev, row in zip([scenario["soc"] * (scenario["seed"] or 0.0)] + [r["grid_part"] for r in rows], rows))
    battery_export = sum(min(max(-r["grid_kw"], 0.0) * STEP / 60.0, max(r["battery_kw"], 0.0) * STEP / 60.0) for r in rows)
    summary = {
        "name": name,
        "title": scenario["title"],
        "story": scenario["story"],
        "cost_off": round(off[0], 2),
        "cost_on": round(on[0], 2),
        "cost_kernel": round(kernel[0], 2),
        "saving": round(off[0] - on[0], 2),
        "refund_kwh": round(refund_kwh, 3),
        "recount_kwh": round(recounted, 3),
        "grid_stored_kwh": round(grid_charged, 3),
        "battery_export_kwh": round(battery_export, 3),
        "export_kwh": round(on[3], 3),
        "start_grid_kwh": round(scenario["soc"] * (scenario["seed"] or 0.0), 3),
        "end_grid_kwh": rows[-1]["grid_part"],
        "failures": failures,
    }
    return summary, rows, failures


REPORT_HEAD = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Export tax refund simulation</title>
<meta name="claude:search" content="A test report for a home battery planner feature that credits energy tax refunded on exported grid-charged battery energy. Four 48-hour simulated scenarios each show charts of stored grid and PV energy, power flows and cumulative refunded energy, plus step tables and pass or fail checks.">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:16px;color:#222;max-width:1200px}details{overflow-x:auto}
h1{font-size:22px}h2{font-size:18px;margin-top:36px;border-top:1px solid #ddd;padding-top:18px}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:4px 8px;text-align:right}th{background:#f4f4f4}
td:first-child,th:first-child{text-align:left}.pass{color:#137333;font-weight:600}.fail{color:#b3261e;font-weight:600}
.charts{display:grid;grid-template-columns:1fr;gap:12px}.chart{height:240px}details{margin-top:10px}.note{color:#555;font-size:14px}
</style></head><body>
"""


def write_report(out, summaries, all_rows):
    """Write report.html with a summary table, and charts and a step table per scenario"""
    parts = [REPORT_HEAD]
    parts.append("<h1>Export tax refund (#6735) - stage 2 engine simulation</h1>")
    parts.append(
        "<p class='note'>Fixed charge and export windows, 48 hours, 5-minute steps. 10 kWh battery, 5 kW, 96% inverter and 97% battery efficiency, 0.5 kWh reserve. "
        "Import = (day-ahead + {:.2f}c) x {:.2f} VAT + {:.2f}c energy tax; export = day-ahead. Refund rate {:.2f}c/kWh. Costs are the engine's plan metric in cents over 48 hours.</p>".format(MARKUP, VAT, TAX, TAX)
    )
    parts.append(
        "<table><tr><th>Scenario</th><th>Checks</th><th>Cost, refund off</th><th>Cost, refund on</th><th>Kernel</th><th>Saving</th><th>Refunded kWh</th><th>Re-count kWh</th><th>Grid kWh stored</th><th>Battery to grid kWh</th><th>Grid kWh left at end</th></tr>"
    )
    for s in summaries:
        status = "<span class='pass'>pass</span>" if not s["failures"] else "<span class='fail'>{} failed</span>".format(len(s["failures"]))
        parts.append(
            "<tr><td><a href='#{name}'>{title}</a></td><td>{status}</td><td>{cost_off}</td><td>{cost_on}</td><td>{cost_kernel}</td><td>{saving}</td><td>{refund_kwh}</td><td>{recount_kwh}</td><td>{grid_stored_kwh}</td><td>{battery_export_kwh}</td><td>{end_grid_kwh}</td></tr>".format(
                status=status, **s
            )
        )
    parts.append("</table>")
    for s in summaries:
        rows = all_rows[s["name"]]
        parts.append("<h2 id='{}'>{}</h2><p class='note'>{}</p>".format(s["name"], s["title"], s["story"]))
        if s["failures"]:
            parts.append("<p class='fail'>" + "<br>".join(s["failures"][:20]) + "</p>")
        parts.append("<div class='charts'><div class='chart'><canvas id='soc_{0}'></canvas></div><div class='chart'><canvas id='flow_{0}'></canvas></div><div class='chart'><canvas id='refund_{0}'></canvas></div></div>".format(s["name"]))
        parts.append(
            "<details><summary>Step table ({} steps)</summary><table><tr><th>Time</th><th>PV kWh</th><th>Load kWh</th><th>Battery kW</th><th>Grid kW</th><th>SoC</th><th>Grid part</th><th>PV part</th><th>Refund kWh</th><th>Import c</th><th>Export c</th></tr>".format(
                len(rows)
            )
        )
        for r in rows:
            parts.append(
                "<tr><td>{time}</td><td>{pv_kwh:.3f}</td><td>{load_kwh:.3f}</td><td>{battery_kw:.2f}</td><td>{grid_kw:.2f}</td><td>{soc_after:.2f}</td><td>{grid_part:.3f}</td><td>{pv_part:.3f}</td><td>{refund_kwh:.4f}</td><td>{import_rate:.2f}</td><td>{export_rate:.2f}</td></tr>".format(
                    **r
                )
            )
        parts.append("</table></details>")
    data = {name: rows for name, rows in all_rows.items()}
    parts.append("<script>const DATA=" + json.dumps(data) + ";")
    parts.append("""
const opts=(title,stacked)=>({responsive:true,maintainAspectRatio:false,animation:false,interaction:{mode:'index',intersect:false},
 plugins:{title:{display:true,text:title},legend:{position:'bottom'}},elements:{point:{radius:0}},
 scales:{x:{ticks:{maxTicksLimit:16}},y:{stacked:stacked}}});
for(const [name,rows] of Object.entries(DATA)){
 const labels=rows.map(r=>r.time);
 new Chart(document.getElementById('soc_'+name),{type:'line',data:{labels,datasets:[
  {label:'Grid part (kWh)',data:rows.map(r=>r.grid_part),fill:'origin',backgroundColor:'rgba(214,96,77,0.45)',borderColor:'rgb(214,96,77)',borderWidth:1},
  {label:'PV part (kWh)',data:rows.map(r=>r.pv_part),fill:'-1',backgroundColor:'rgba(244,190,62,0.45)',borderColor:'rgb(222,160,30)',borderWidth:1}]},
  options:opts('Stored energy: grid part and PV part (stacked = SoC)',true)});
 new Chart(document.getElementById('flow_'+name),{type:'line',data:{labels,datasets:[
  {label:'PV kW',data:rows.map(r=>r.pv_kwh*12),borderColor:'rgb(222,160,30)',borderWidth:1.5},
  {label:'Load kW',data:rows.map(r=>r.load_kwh*12),borderColor:'rgb(90,90,90)',borderWidth:1.5},
  {label:'Battery kW (+ discharge)',data:rows.map(r=>r.battery_kw),borderColor:'rgb(66,133,244)',borderWidth:1.5},
  {label:'Grid kW (+ import, - export)',data:rows.map(r=>r.grid_kw),borderColor:'rgb(52,168,83)',borderWidth:1.5}]},
  options:opts('Power flows',false)});
 let cum=0;const cumulative_refund=rows.map(r=>(cum+=r.refund_kwh));
 new Chart(document.getElementById('refund_'+name),{type:'line',data:{labels,datasets:[
  {label:'Refunded kWh (cumulative)',data:cumulative_refund,borderColor:'rgb(214,96,77)',borderWidth:2,yAxisID:'y'},
  {label:'Import c/kWh',data:rows.map(r=>r.import_rate),borderColor:'rgb(120,120,200)',borderWidth:1,borderDash:[4,3],yAxisID:'y1'},
  {label:'Export c/kWh',data:rows.map(r=>r.export_rate),borderColor:'rgb(52,168,83)',borderWidth:1,borderDash:[4,3],yAxisID:'y1'}]},
  options:{...opts('Refunded energy and rates',false),scales:{x:{ticks:{maxTicksLimit:16}},y:{position:'left',title:{display:true,text:'kWh'}},y1:{position:'right',grid:{drawOnChartArea:false},title:{display:true,text:'c/kWh'}}}}});
}
</script></body></html>
""")
    with open(os.path.join(out, "report.html"), "w") as handle:
        handle.write("\n".join(parts))


def main():
    """Run every scenario, write the report and CSVs, exit 1 on any failed check"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="/tmp/refund_sim", help="output directory")
    parser.add_argument("--scenario", action="append", help="run only these scenarios (default all)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    my_predbat = create_predbat()
    summaries = []
    all_rows = {}
    failed = False
    for name, scenario in SCENARIOS.items():
        if args.scenario and name not in args.scenario:
            continue
        summary, rows, failures = check_scenario(name, scenario, my_predbat)
        summaries.append(summary)
        all_rows[name] = rows
        with open(os.path.join(args.out, name + ".csv"), "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(
            "{:28s} {} cost off {:8.2f} on {:8.2f} kernel {:8.2f} saving {:7.2f} refund {:6.3f} kWh re-count {:6.3f} kWh stored grid {:6.3f} kWh".format(
                name, "PASS" if not failures else "FAIL", summary["cost_off"], summary["cost_on"], summary["cost_kernel"], summary["saving"], summary["refund_kwh"], summary["recount_kwh"], summary["grid_stored_kwh"]
            )
        )
        for failure in failures[:10]:
            print("    " + failure)
        failed |= bool(failures)
    write_report(args.out, summaries, all_rows)
    with open(os.path.join(args.out, "summary.json"), "w") as handle:
        json.dump(summaries, handle, indent=2)
    print("Report: {}".format(os.path.join(args.out, "report.html")))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
