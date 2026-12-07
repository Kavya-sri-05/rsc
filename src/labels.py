"""Label definitions and mappings for ICBHI 2017 and SPRSound."""
from __future__ import annotations

import re

# ---------------- ICBHI 2017 (respiratory-cycle level, 4 classes) ----------------
ICBHI_CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]


def icbhi_label(crackle: int, wheeze: int) -> int:
    """(0,0)->Normal 0 | (1,0)->Crackle 1 | (0,1)->Wheeze 2 | (1,1)->Both 3"""
    return int(crackle) + 2 * int(wheeze)


# ---------------- SPRSound ----------------
# Task 1-2 (event level, 7 classes); Task 1-1 is the binary Normal / Adventitious view.
SPR_EVENT_CLASSES = [
    "Normal", "Rhonchi", "Wheeze", "Stridor",
    "Coarse Crackle", "Fine Crackle", "Wheeze+Crackle",
]
# Task 2-2 (record level, 5 classes); Task 2-1 is the 3-class view below.
SPR_RECORD_CLASSES = ["Normal", "CAS", "DAS", "CAS & DAS", "Poor Quality"]
SPR_RECORD_3CLASS = ["Normal", "Adventitious", "Poor Quality"]
SPR_BINARY = ["Normal", "Adventitious"]


def _key(s: str) -> str:
    """Lower-case and keep letters only so 'Wheeze & Crackle' == 'Wheeze+Crackle'."""
    return re.sub(r"[^a-z]", "", str(s).lower())


_EVENT_LOOKUP = {_key(n): i for i, n in enumerate(SPR_EVENT_CLASSES)}
_RECORD_LOOKUP = {_key(n): i for i, n in enumerate(SPR_RECORD_CLASSES)}


def spr_event_label(name: str) -> int | None:
    return _EVENT_LOOKUP.get(_key(name))


def spr_record_label(name: str) -> int | None:
    return _RECORD_LOOKUP.get(_key(name))


def spr_event_binary(label_id: int) -> int:
    """Task 1-1: 0 = Normal, 1 = Adventitious."""
    return 0 if label_id == 0 else 1


def spr_record_3class(label_id: int) -> int:
    """Task 2-1: 0 = Normal, 1 = Adventitious (CAS/DAS/CAS&DAS), 2 = Poor Quality."""
    if label_id == 0:
        return 0
    if label_id == 4:
        return 2
    return 1
