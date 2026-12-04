# Fleet scenario basket

Checks whether the plan Predbat makes for a multi-inverter site is one the inverters can deliver, and compares ways of planning it
(for example `fleet_power_curves_enable` off and on, or two implementations of the fleet curves).

Predbat plans a site with several inverters as one battery. When the inverters are not level (different sizes, different charge
levels, a held rate) the plan can count on a forced charge or a forced export that the inverters cannot deliver, because one of
them is full or at its reserve first. The tool plans a basket of synthetic scenarios and, for each plan, moves every inverter by
what it can really deliver and reports the **shortfall**: the forced charge and forced export the plan counted on that the
inverters could not do. Smaller is better.

## What it measures, and what it does not

- The shortfall is the energy of forced charge and forced export (charge and export windows) that cannot be delivered. Passive
  discharge into the house is moved by the model too, but it is never counted as a shortfall.
- It is **open loop**: one plan for the next 24 hours, no re-plans. In live use Predbat re-plans every few minutes and corrects
  drift, so absolute numbers here are larger than a live site would see. The comparison between variants is the useful result.
- The plan's cost is not compared. If a plan cannot be delivered its cost is misleading anyway, and cost depends on the inverter
  and rate mix of each scenario.
- The per-inverter model in `inverter_model.py` shares forced charge and export by rate, as the executor does. Passive discharge
  drains the third inverter first and then the first two at 75% and 25%. That is measured on one site and is only a model
  assumption; change `PASSIVE_FIRST_INDEX` and `PASSIVE_SPLIT` for another fleet.

## The basket

Each scenario takes load, PV forecast and settings from a `predbat_debug_*.yaml` dump and replaces:

| Dimension | Values |
| --------- | ------ |
| Tariff (`rates.py`) | `cosy_flat`, `cosy_agile` (Cosy import with Agile Outgoing export), `go_flat`, `go_agile` (Go, one cheap overnight rate), `agile_agile`, `flux`. Flat export is 12p. Agile is one day of half-hourly rates |
| Season | `winter` (the dump's own PV and load) or `summer` (long PV day, half the load) |
| Fleet | `home` (the dump's own inverters), `pair` (two matched 9.5 kWh), `mixed` (9.5 and 5.2 kWh), `big` (13.5 and 19 kWh at 5 kW) |
| Start | `balanced` (all inverters 60%) or `uneven` (two at 95%, one at 25%) |

`pair` with a `balanced` start is a control: matched inverters at the same level should show no shortfall in any variant.

## Running it

Run from the repository root. The environment is passed through, so use whatever your checkout needs to run its tests.

```bash
python3 tools/fleet_basket/basket.py run --dump coverage/debug/predbat_debug_20261127-133000.yaml.txt --out /tmp/basket
python3 tools/fleet_basket/basket.py score --out /tmp/basket
```

`--set NAME=JSON` overrides a Predbat setting in every scenario, for example `--set best_soc_max=18 --set set_charge_low_power=true` for partial
charge targets with low-power charging (the replay then runs as `best`, as the planner does, so the slower charge is what is scored).

By default `run` compares `fleet_power_curves_enable` off and on in the current checkout. Add `--dump` for more start times (each
dump is a different time of day and day), and `--tariffs`, `--seasons`, `--fleets` and `--starts` to run a subset. Results already in
`--out` are kept, so an interrupted run carries on. The basket is 96 scenarios per dump and variant (six tariffs, two seasons, four fleets, two
starts). The first sweep, 288 runs (96 scenarios in each of three variants), took about 25 minutes at `--jobs 2`.

To compare two implementations, give each variant a checkout of Predbat and whether the option is on:

```bash
python3 tools/fleet_basket/basket.py run --dump DUMP --out /tmp/basket \
    --variant off=.:off --variant level=../batpred-level:on --variant window=.:on
python3 tools/fleet_basket/basket.py score --out /tmp/basket --baseline off
```

`score` prints a table of the shortfall per scenario, totals per variant (charge side, export side, planned forced export, export
income at risk), the number of scenarios over the threshold and the scenarios where a variant is worse than the baseline. Those
last two lists are where to look for plans that need investigating.

## Plans from real debug dumps

`plan_all.py` plans each real dump with each variant and compares how deliverable the plans are, so the variants are judged from
the same real state, whatever each day did. Nothing in the dump is replaced: its inverters, states of charge, rates, load and PV
are the real ones. Blocks name which variant was live when each dump was taken, so the plans made while a variant was live sit next
to what the other variants would have planned. `plan_check.py` plans a single dump.

```bash
python3 tools/fleet_basket/plan_all.py run --dump DUMP [--dump DUMP ...] --out /tmp/plans \
    --variant off=.:off --variant level=../batpred-level:on --variant window=.:on
python3 tools/fleet_basket/plan_all.py score --out /tmp/plans --baseline off \
    --block level=20261129-1825 --block window=20261130-0930 --block off=20261202-0000
```

The shortfall is open loop, so it overstates what a live system sees after re-plans. It measures what the plan counted on, not what
happened. To compare predicted with actual state of charge, use `tools/plan_accuracy.py`.

## Closed-loop replay of a real day

`replay.py` replays a real day forwards with the debug dump taken before it and the Predbat log after it (see "Replaying a log
forwards" in `docs/developing.md`, and `tools/triage_replay.py` for joining rotated logs). Every simulated gap moves each inverter by
what it can deliver, so re-plans see the real per-inverter state and the shortfall is measured in the loop rather than open loop.
It also reports the cost, which is only meaningful alongside the shortfall.

```bash
python3 tools/fleet_basket/replay.py run --yaml DUMP [--yaml DUMP ...] --log predbat.log --until 01:30 --out /tmp/replay \
    --variant off=.:off --variant on=.:on
python3 tools/fleet_basket/replay.py score --out /tmp/replay
```

## When fleet power curves help

Measured over the 96 scenarios of the basket on one winter dump at 13:30, forced charge plus forced export shortfall in kWh:

| | Off | Level curves | Window curves |
| - | --- | ------------ | ------------- |
| Total | 36.4 | 26.5 | 12.0 |
| Forced charge | 19.9 | 9.2 | 10.6 |
| Forced export | 16.6 | 17.2 | 1.4 |

- Uneven or mixed fleets gain most. A matched fleet starting level gains nothing, and can lose a little.
- Tariffs that swing between charging and discharging several times a day (Agile import with Agile export, and to a lesser degree a
  cheap overnight rate with Agile export) gain less, because the curves are made once per plan and cannot follow repeated cycles.
- Forced export benefits most from a curve that starts from the inverters' real states until the first long charge window, because
  until then nothing has levelled them.

## Adding to it

- A tariff: add its 48 half-hourly import and export lists to `rates.py` and an entry in `TARIFFS`.
- A fleet or start: add it to `FLEETS` or `STARTS` in `scenario.py`, and to the lists in `basket.py`.
- Tests: `python3 tools/test_fleet_basket.py` (needs the Predbat dependencies; it runs under pre-commit).
