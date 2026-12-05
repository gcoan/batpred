"""
Per-inverter battery model shared by the scenario basket and the closed-loop replay.

Predbat plans a fleet of inverters as one battery. This moves each inverter's own state of charge by the aggregate change the
plan asked for, limited by what each inverter can really deliver (its own rate, its reserve and its capacity), and reports the
energy the plan counted on that the inverters could not deliver (the "shortfall").

Forced charge and forced export are shared by the inverters in proportion to their rates, which is what the executor does.
Passive discharge into the house load has no rule Predbat can set, so it is a model assumption (below). The shortfall that
matters, forced charge and forced export, does not depend on it much; it only decides how uneven the inverters are when a
forced action starts.
"""

import sys
from pathlib import Path

# Append so a tree already first on the path (the one under test) wins
sys.path.append(str(Path(__file__).resolve().parents[2] / "apps" / "predbat"))

from utils import _share_by_weight  # noqa: E402

# Passive discharge order for a fleet of three or more inverters, as measured on the fleet this tool was written for:
# the inverter at this index in the list drains first, then the first two share what is left in these proportions.
# A fleet of one or two inverters shares passive discharge by rate.
PASSIVE_FIRST_INDEX = 2
PASSIVE_SPLIT = (0.75, 0.25)


def getv(inverter, name):
    """Read a field from an inverter object or dictionary"""
    return inverter[name] if isinstance(inverter, dict) else getattr(inverter, name)


def setv(inverter, name, value):
    """Set a field on an inverter object or dictionary"""
    if isinstance(inverter, dict):
        inverter[name] = value
    else:
        setattr(inverter, name, value)


def move_soc(want, soc, cap, reserve, rate_charge, rate_discharge, minutes, loss_charge, loss_discharge, forced):
    """
    Move the inverters' states of charge (kWh, one per inverter) by want kWh in total over minutes.
    Rates are kW per minute. Returns (new states of charge, shortfall in kWh).
    """
    members = range(len(soc))
    if want > 0:
        room = [min(max(cap[i] - soc[i], 0.0), rate_charge[i] * minutes * loss_charge) for i in members]
        moved = _share_by_weight(want, room, rate_charge)
        return [soc[i] + moved[i] for i in members], max(want - sum(moved), 0.0)

    room = [min(max(soc[i] - reserve[i], 0.0), rate_discharge[i] * minutes / loss_discharge) for i in members]
    count = len(soc)
    if forced or count <= PASSIVE_FIRST_INDEX:
        moved = _share_by_weight(-want, room, rate_discharge)
    else:
        first = min(-want, room[PASSIVE_FIRST_INDEX])
        others = [i for i in members if i != PASSIVE_FIRST_INDEX]
        weights = [0.0] * count
        for i, share in zip(others, PASSIVE_SPLIT):
            weights[i] = share
        left = [room[i] if weights[i] > 0 else 0.0 for i in members]
        shared = _share_by_weight(-want - first, left, weights)
        moved = [shared[i] for i in members]
        moved[PASSIVE_FIRST_INDEX] = first
    return [soc[i] - moved[i] for i in members], max(-want - sum(moved), 0.0)


def fit_total(soc, cap, reserve, target):
    """
    Bring the inverters' states of charge to a total of target kWh, giving or taking the difference in proportion to each inverter's
    room (capacity less its charge, or its charge less its reserve), so none goes above its capacity or below its reserve.
    Used to put the model back on the plan's own state of charge after a shortfall; scaling every inverter by the same factor
    would push a full inverter above its capacity. Returns the new states of charge.
    """
    diff = target - sum(soc)
    members = range(len(soc))
    if diff >= 0:
        room = [max(cap[i] - soc[i], 0.0) for i in members]
        moved = _share_by_weight(diff, room, room)
        return [soc[i] + moved[i] for i in members]
    room = [max(soc[i] - reserve[i], 0.0) for i in members]
    moved = _share_by_weight(-diff, room, room)
    return [soc[i] - moved[i] for i in members]
