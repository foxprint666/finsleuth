"""Shared graph and date utility helpers."""

from __future__ import annotations

from datetime import date
import pandas as pd


def build_entity_lookup(entities_df: pd.DataFrame) -> dict[str, dict]:
    """Return {entity_id: row_dict} lookup from entities DataFrame."""
    if entities_df.empty:
        return {}
    return {str(row["entity_id"]): row.to_dict() for _, row in entities_df.iterrows()}


def parse_date_safe(val: object) -> date | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    return date.fromisoformat(s[:10])
