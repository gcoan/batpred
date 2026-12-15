# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
# fmt: off
# pylint: disable=consider-using-f-string
# pylint: disable=line-too-long
"""
PROTOTYPE: one battery per inverter for the prediction engine (#830, #4856 F3).

The prediction engine models one aggregate battery. That overstates what a multi-inverter fleet can do once one inverter
is empty or full, as its share of the fleet's rate is then gone. FleetBatteries tracks each inverter's own SoC alongside
the aggregate and limits each simulated step to what the inverters can really deliver. The aggregate SoC stays the master
figure for everything else in the engine.

Chosen with per_inverter_model in apps.yaml: off (the default), judge (the plan is searched for as normal and only the
final, saved plan is run through this model) or plan (every candidate plan is, on the Python engine, as the C++ kernel does
not have this model).
"""

import math

from battery_rate_grid import rate_grid_curve
from utils import find_charge_rate, rate_curve_function

PER_INVERTER_MODEL_OFF = "off"
PER_INVERTER_MODEL_JUDGE = "judge"
PER_INVERTER_MODEL_PLAN = "plan"
PER_INVERTER_MODELS = (PER_INVERTER_MODEL_OFF, PER_INVERTER_MODEL_JUDGE, PER_INVERTER_MODEL_PLAN)

# Energy below this (kWh) is rounding
TINY_KWH = 1e-12

# The inverters' capacities must add up to the simulated battery to within this fraction for the model to apply
CAPACITY_TOLERANCE = 0.01


def parse_per_inverter_model(value):
    """
    The (mode, warning) for a per_inverter_model setting. YAML reads a bare off as False and on as True; on is not one of the
    choices, as it does not say which of the two it means, so it and anything else unknown is off with a warning.
    """
    if value is None or value is False:
        return PER_INVERTER_MODEL_OFF, None
    mode = str(value).strip().lower()
    if mode in ("", "false"):
        return PER_INVERTER_MODEL_OFF, None
    if mode in PER_INVERTER_MODELS:
        return mode, None
    return PER_INVERTER_MODEL_OFF, "per_inverter_model '{}' is not one of {}, the per-inverter model is off".format(value, ", ".join(PER_INVERTER_MODELS))


def _whole_number(value):
    """
    A whole number from an apps.yaml value: an integer, a float or a string that is a whole number. Booleans, fractions, NaN and infinity are
    refused (ValueError), as they are almost certainly a mistake for an inverter or sequence number.
    """
    if isinstance(value, bool):
        raise ValueError("a boolean is not a whole number")
    number = float(value)
    if not math.isfinite(number) or number != int(number):
        raise ValueError("not a whole number")
    return int(number)


def parse_demand_sequence(raw, count):
    """
    Validate the demand_discharge_sequence setting: the order in which the inverters supply the house when nothing is being
    exported, as a list of {inverter_num, sequence, weight}. Inverters with the lowest sequence number supply the load first, in
    proportion to their weights, and the next sequence number takes over what those cannot supply. The same setting and the same
    checks as in the fleet power curves (#6731), so the two can be merged when both are in.

    Args:
        raw: the setting as read from apps.yaml (anything; None or empty means not set)
        count: the number of inverters

    Returns:
        (entries, warnings): the usable entries as dictionaries with integer inverter_num and sequence and a positive float
        weight (default 100), and a message for each entry that was skipped
    """
    entries = []
    warnings = []
    if not raw:
        return entries, warnings
    if not isinstance(raw, list):
        return entries, ["demand_discharge_sequence should be a list of entries with inverter_num, sequence and weight"]
    seen = set()
    for item in raw:
        try:
            inverter_num = _whole_number(item["inverter_num"])
            sequence = _whole_number(item["sequence"])
            weight = float(item.get("weight", 100))
            if not math.isfinite(weight):
                raise ValueError("weight is not a finite number")
        except (TypeError, ValueError, OverflowError, KeyError, AttributeError):
            warnings.append("demand_discharge_sequence entry {} needs a whole inverter_num and sequence, and a numeric weight".format(item))
            continue
        if inverter_num < 0 or inverter_num >= count:
            warnings.append("demand_discharge_sequence entry {} is for inverter {} but there are {} inverters (numbered from 0)".format(item, inverter_num, count))
        elif sequence < 0 or weight <= 0:
            warnings.append("demand_discharge_sequence entry {} needs a sequence of 0 or more and a weight above 0".format(item))
        elif inverter_num in seen:
            warnings.append("demand_discharge_sequence lists inverter {} more than once, using the first entry".format(inverter_num))
        else:
            seen.add(inverter_num)
            entries.append({"inverter_num": inverter_num, "sequence": sequence, "weight": weight})
    return entries, warnings


def share_by_weight(total, room, weights):
    """Share total across members in proportion to their weights, giving what a member has no room for to the others."""
    out = [0.0] * len(room)
    open_members = [i for i in range(len(room)) if room[i] > TINY_KWH and weights[i] > 0]
    left = total
    while open_members and left > TINY_KWH:
        total_weight = sum(weights[i] for i in open_members)
        shares = {i: left * weights[i] / total_weight for i in open_members}
        full = [i for i in open_members if shares[i] > room[i]]
        if not full:
            for i in open_members:
                out[i] = shares[i]
            return out
        for i in full:
            left -= room[i]
            out[i] = room[i]
            open_members.remove(i)
    return out


class FleetBatteries:
    """
    The batteries of a multi-inverter system, one entry per inverter: SoC, capacity and reserve in kWh, rates in kW per minute.

    An inverter's share of the fleet's rate in any step is its own maximum rate over the fleet's, which is how the executor
    shares a change between them. The exception is the house load, when nothing is being exported: the inverters settle that
    between themselves, so demand_groups can say in what order they supply it.
    """

    def __init__(self, soc, cap, reserve, rate_charge, rate_discharge, rate_export, rate_min, demand_groups=None):
        """Hold the per-inverter figures; see from_inverters() for building them from the live inverters."""
        self.soc = list(soc)
        self.cap = cap
        self.reserve = reserve
        self.rate_charge = rate_charge
        self.rate_discharge = rate_discharge
        self.rate_export = rate_export
        self.rate_min = rate_min
        self.demand_groups = demand_groups
        self.count = len(self.soc)
        self.total_charge = sum(rate_charge)
        # Set by set_curves() for the battery temperature of the step being simulated
        self.charge_curves = None
        self.charge_lookups = None
        self.discharge_lookups = None
        # What each inverter could charge and discharge at most in this step, set by the *_step_limit() methods
        self.charge_parts = None
        self.discharge_parts = None
        self.discharge_groups = [rate_discharge]

    @classmethod
    def from_inverters(cls, inverters, soc_total, soc_max, demand_sequence=None):
        """
        Build from the inverter objects, or the dictionaries a debug dump holds them as. None when the model does not apply: a
        single inverter, or inverters that do not add up to the battery being simulated (a what-if with another battery size).

        demand_sequence is the checked demand_discharge_sequence setting (parse_demand_sequence), empty when it is not set.
        """

        def column(name):
            """One figure for every inverter."""
            return [inverter[name] if isinstance(inverter, dict) else getattr(inverter, name) for inverter in inverters]

        if not inverters or len(inverters) < 2:
            return None
        cap = column("soc_max")
        if soc_max <= 0 or abs(sum(cap) - soc_max) > soc_max * CAPACITY_TOLERANCE:
            return None
        soc = column("soc_kw")
        listed = sum(soc)
        if listed > 0:
            # The aggregate is rounded, so bring the two level
            soc = [min(value * soc_total / listed, limit) for value, limit in zip(soc, cap)]
        rate_discharge = column("battery_rate_max_discharge")
        return cls(soc, cap, column("reserve"), column("battery_rate_max_charge"), rate_discharge, column("battery_rate_max_export"), column("battery_rate_min"), cls.build_demand_groups(demand_sequence, rate_discharge))

    @staticmethod
    def build_demand_groups(demand_sequence, rate_discharge):
        """
        The weights the house load is shared by, one list per sequence number in order (0 for an inverter not in it), then the
        inverters that were not listed by their discharge rates. None without a sequence: all of them by their discharge rates.
        """
        listed = [entry for entry in demand_sequence or [] if entry["inverter_num"] < len(rate_discharge)]
        if not listed:
            return None
        groups = []
        for level in sorted({entry["sequence"] for entry in listed}):
            weights = [0.0] * len(rate_discharge)
            for entry in listed:
                if entry["sequence"] == level:
                    weights[entry["inverter_num"]] = entry["weight"]
            groups.append(weights)
        numbers = {entry["inverter_num"] for entry in listed}
        if len(numbers) < len(rate_discharge):
            groups.append([0.0 if i in numbers else rate for i, rate in enumerate(rate_discharge)])
        return groups

    def copy(self):
        """A fresh copy to run one simulation on."""
        return FleetBatteries(self.soc, self.cap, self.reserve, self.rate_charge, self.rate_discharge, self.rate_export, self.rate_min, self.demand_groups)

    def build_curves(self, grids, temperature):
        """
        Each inverter's own charge curve, and its charge and discharge rate lookups, for one battery temperature. grids holds each
        inverter's (charge, discharge) rate grids, from Fetch.inverter_rate_grids().
        """
        charge_curves = [rate_grid_curve(grid[0], temperature, rated=rate) for grid, rate in zip(grids, self.rate_charge)]
        discharge_curves = [rate_grid_curve(grid[1], temperature, rated=rate) for grid, rate in zip(grids, self.rate_discharge)]
        return charge_curves, [rate_curve_function(curve) for curve in charge_curves], [rate_curve_function(curve) for curve in discharge_curves]

    def set_curves(self, curves):
        """Use the curves build_curves() gave for the battery temperature of the steps that follow."""
        self.charge_curves, self.charge_lookups, self.discharge_lookups = curves

    def discharge_step_limit(self, fleet_rate, scaling, step, loss, export=False):
        """
        The most the fleet can discharge in a step, in kWh: each inverter's share of the fleet rate, held to what its own
        discharge curve allows at its own SoC and to what it has above its reserve.
        """
        rates = self.rate_export if export else self.rate_discharge
        total_rate = sum(rates)
        self.discharge_groups = [rates] if export or not self.demand_groups else self.demand_groups
        if total_rate <= 0:
            self.discharge_parts = [0.0] * self.count
            return 0.0
        parts = []
        for i in range(self.count):
            rate = self.discharge_lookups[i](round(self.soc[i], 1), fleet_rate * rates[i] / total_rate, self.cap[i], rates[i], self.rate_min[i]) * scaling
            parts.append(min(rate * step, max(self.soc[i] - self.reserve[i], 0.0) * loss))
        self.discharge_parts = [part / loss for part in parts]
        return sum(parts)

    def charge_step_limit(self, fleet_rate, scaling, step, loss):
        """
        The most the fleet can charge in a step, in kWh: each inverter's share of the fleet rate, held to what its own charge
        curve allows at its own SoC and to the room it has left.
        """
        if self.total_charge <= 0:
            self.charge_parts = [0.0] * self.count
            return 0.0
        parts = []
        for i in range(self.count):
            rate = self.charge_lookups[i](round(self.soc[i], 1), fleet_rate * self.rate_charge[i] / self.total_charge, self.cap[i], self.rate_charge[i], self.rate_min[i]) * scaling
            parts.append(min(rate * step, max(self.cap[i] - self.soc[i], 0.0) * loss))
        self.charge_parts = parts
        return sum(parts)

    def forced_charge_step(self, minute, window, charge_kwh, low_power, margin, scaling, step, loss, pv_window_kwh, pv_threshold_w, solar_full_rate):
        """
        What the fleet charges in a step of a charge window, in kWh. charge_kwh is what the aggregate has left to its target. As in
        the executor, each inverter finds its own (low power) rate for its own share of that, on its own charge curve.
        """
        room = [max(self.cap[i] - self.soc[i], 0.0) for i in range(self.count)]
        wanted = share_by_weight(max(charge_kwh, 0.0), room, self.rate_charge)
        parts = [0.0] * self.count
        for i in range(self.count):
            if room[i] <= TINY_KWH or self.rate_charge[i] <= 0:
                continue
            share = self.rate_charge[i] / self.total_charge
            _, rate = find_charge_rate(
                minute,
                self.soc[i],
                window,
                self.soc[i] + wanted[i],
                self.rate_charge[i],
                self.cap[i],
                self.charge_curves[i],
                low_power,
                margin,
                self.rate_min[i],
                scaling,
                loss,
                None,
                pv_window_kwh=pv_window_kwh * share,
                low_power_pv_threshold_w=pv_threshold_w * share,
                solar_full_rate=solar_full_rate,
            )
            parts[i] = min(rate * step, room[i] * loss)
        self.charge_parts = parts
        return sum(parts)

    def apply(self, delta_soc):
        """Move the inverters' SoCs by the change the aggregate has just made, so the two stay level."""
        if delta_soc < 0:
            change = -delta_soc
            room = [max(self.soc[i] - self.reserve[i], 0.0) for i in range(self.count)]
            able = [min(room[i], self.discharge_parts[i]) for i in range(self.count)]
            moved = [0.0] * self.count
            left = change
            for weights in self.discharge_groups:
                # An inverter in an earlier group that is empty or already at its full rate leaves the rest to the next group
                taken = share_by_weight(left, able, weights)
                moved = [moved[i] + taken[i] for i in range(self.count)]
                left -= sum(taken)
                if left <= TINY_KWH:
                    break
            sign = -1.0
            weights = self.rate_discharge
        elif delta_soc > 0:
            change = delta_soc
            room = [max(self.cap[i] - self.soc[i], 0.0) for i in range(self.count)]
            moved = share_by_weight(change, room, self.charge_parts)
            sign = 1.0
            weights = self.rate_charge
        else:
            return
        left = change - sum(moved)
        if left > TINY_KWH:
            # A path this model does not limit (PV charging a hybrid on the DC side, a freeze export leak) moved more than the
            # parts above allow: spread the rest over the room there is
            extra = share_by_weight(left, [room[i] - moved[i] for i in range(self.count)], weights)
            moved = [moved[i] + extra[i] for i in range(self.count)]
        self.soc = [self.soc[i] + sign * moved[i] for i in range(self.count)]
