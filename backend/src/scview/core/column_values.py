"""A value asked for that an obs column does not have, said with the values it does have.

QA round 12 (MCP, 709k-cell atlas): ``group_b "OPC"`` where the label is "oligodendrocyte
precursor cell" answered "Each group needs at least 3 cells (astrocyte: 67750, OPC: 0)", and
sub-clustering a group that does not exist answered with a 27.6 GB memory refusal. A typo
should be told it is a typo, before anything is counted or read.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable

import pandas as pd

LIST_AT_MOST = 20  # every value is listed when there are this few


def present(col: pd.Series) -> list[str]:
    """The column's values that some cell has, as text (missing values left out), in order."""
    return [str(v) for v in pd.unique(col.dropna().astype(str))]


def missing_value(value: str, column: str, values: Iterable[str]) -> str:
    """"'OPC' is not a value of 'cell_type'." with the closest values (spelling, case, or
    one containing the other), and every value when there are at most ``LIST_AT_MOST``."""
    values = [str(v) for v in values]
    key = str(value).strip().lower()
    lower = {v.lower(): v for v in values}
    close = [lower[k] for k in difflib.get_close_matches(key, list(lower), n=3, cutoff=0.6)]
    close += [v for k, v in lower.items() if min(len(k), len(key)) >= 3
              and (key in k or k in key) and v not in close]
    msg = f"'{value}' is not a value of '{column}'."
    if close[:3]:
        msg += f" Closest: {', '.join(close[:3])}."
    if len(values) <= LIST_AT_MOST:
        msg += f" Its values: {', '.join(values)}."
    else:
        msg += f" It has {len(values):,} values."
    return msg
