"""Exact and Monte-Carlo Shapley value attribution for CM-THF entity risk scores."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

_CMTHF_PATTERNS = {"T_HYPER", "T_CONTRA", "T_HAWKES"}

_OUTPUT_COLUMNS = [
    "entity_id",
    "factor_id",
    "factor_type",
    "factor_subtype",
    "label",
    "shapley_value",
    "share_pct",
    "baseline",
    "total_score",
    "method",
]


def _parse_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    s = str(val).strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return []


def _noisy_or(scores: list[float]) -> float:
    if not scores:
        return 0.0
    prod = 1.0
    for s in scores:
        clipped = max(0.0, min(1.0, float(s)))
        prod *= 1.0 - clipped
    return 1.0 - prod


def _extract_entity_alert_scores(entity_id: str, alerts_df: pd.DataFrame) -> tuple[float, float | None]:
    """Return (baseline_score, total_alert_score_or_none) for ``entity_id``."""
    if alerts_df is None or alerts_df.empty:
        return 0.0, None

    non_cmthf_scores: list[float] = []
    all_scores: list[float] = []
    has_cmthf = False

    for _, row in alerts_df.iterrows():
        ent_ids = _parse_str_list(row.get("entity_ids"))
        if entity_id not in ent_ids:
            continue
        score = float(row.get("score") or 0.0)
        pat = str(row.get("pattern_code") or "").strip().upper()
        all_scores.append(score)
        if pat in _CMTHF_PATTERNS:
            has_cmthf = True
        else:
            non_cmthf_scores.append(score)

    baseline = _noisy_or(non_cmthf_scores)
    if has_cmthf and all_scores:
        return baseline, _noisy_or(all_scores)
    return baseline, None


def _extract_factors(
    entity_id: str,
    hyperedges_df: pd.DataFrame | None,
    contradictions_df: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    factors: list[dict[str, Any]] = []

    if hyperedges_df is not None and not hyperedges_df.empty:
        for _, row in hyperedges_df.iterrows():
            members = _parse_str_list(row.get("member_entity_ids_json"))
            if not members and "member_entity_ids" in row:
                members = _parse_str_list(row.get("member_entity_ids"))
            if entity_id not in members:
                continue
            he_id = str(row.get("hyperedge_id") or f"he_{len(factors)}")
            motif = str(row.get("motif_type") or "HYPEREDGE")
            attr_key = str(row.get("shared_attribute_key") or "")
            order_k = max(2, int(row.get("order_k") or len(members) or 2))
            p_val = row.get("null_p_value")
            p_num = float(p_val) if p_val is not None and pd.notna(p_val) else 1.0
            p_num = max(1e-6, min(1.0, p_num))
            # Strength increases with hyperedge order and statistical significance
            sig_term = 0.25 + min(2.0, -math.log10(p_num) * 0.35)
            weight = sig_term * (1.0 + 0.2 * (order_k - 2))
            label = f"{motif}: {attr_key}" if attr_key else motif
            factors.append(
                {
                    "factor_id": he_id,
                    "factor_type": "hyperedge",
                    "factor_subtype": motif,
                    "label": label,
                    "weight": float(weight),
                }
            )

    if contradictions_df is not None and not contradictions_df.empty:
        for _, row in contradictions_df.iterrows():
            if str(row.get("entity_id") or "") != entity_id:
                continue
            fid = str(row.get("finding_id") or f"cf_{len(factors)}")
            ctype = str(row.get("contradiction_type") or "CONTRADICTION")
            div = float(row.get("divergence_score") or 0.0)
            p_val = row.get("p_value")
            p_num = float(p_val) if p_val is not None and pd.notna(p_val) else 1.0
            p_num = max(1e-6, min(1.0, p_num))
            weight = max(0.05, div) * (1.0 + 0.35 * (1.0 - p_num))
            factors.append(
                {
                    "factor_id": fid,
                    "factor_type": "contradiction",
                    "factor_subtype": ctype,
                    "label": f"{ctype} (div={div:.2f})",
                    "weight": float(weight),
                }
            )

    return factors


def compute_entity_shapley_attribution(
    entity_id: str,
    hyperedges_df: pd.DataFrame,
    contradictions_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    mc_samples: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute exact (k <= 8) or Monte-Carlo (k > 8) Shapley attributions for an entity.

    Each hyperedge motif and cross-modal contradiction involving ``entity_id`` is treated
    as a cooperative player in a risk-scoring game with cross-modal synergy and diminishing
    returns. The resulting Shapley values satisfy efficiency and sum cleanly to
    ``total_score - baseline``.
    """
    factors = _extract_factors(entity_id, hyperedges_df, contradictions_df)
    if not factors:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    baseline, alert_total = _extract_entity_alert_scores(entity_id, alerts_df)
    k = len(factors)
    weights = np.array([f["weight"] for f in factors], dtype=float)
    is_he = np.array([f["factor_type"] == "hyperedge" for f in factors], dtype=bool)
    is_contra = np.array([f["factor_type"] == "contradiction" for f in factors], dtype=bool)

    def _raw_coalition_score(mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        w_sum = float(np.sum(weights[mask]))
        w_he = float(np.sum(weights[mask & is_he]))
        w_co = float(np.sum(weights[mask & is_contra]))
        synergy = 0.25 * math.sqrt(w_he * w_co) if (w_he > 0.0 and w_co > 0.0) else 0.0
        return 1.0 - math.exp(-(w_sum + synergy))

    full_mask = np.ones(k, dtype=bool)
    raw_full = _raw_coalition_score(full_mask)

    if alert_total is not None and alert_total > baseline and raw_full > 0.0:
        total_score = float(alert_total)
        scale = (total_score - baseline) / raw_full
    else:
        total_score = float(baseline + (1.0 - baseline) * raw_full)
        scale = (total_score - baseline) / raw_full if raw_full > 0.0 else 0.0

    def _value(mask: np.ndarray) -> float:
        return baseline + scale * _raw_coalition_score(mask)

    shapley_vals = np.zeros(k, dtype=float)

    if k <= 8:
        method = "exact"
        fact_k = math.factorial(k)
        fact_cache = [math.factorial(m) for m in range(k + 1)]
        # Precompute v(S) for all 2^k subsets
        n_subsets = 1 << k
        v_cache = np.empty(n_subsets, dtype=float)
        for bits in range(n_subsets):
            mask = np.array([(bits >> i) & 1 for i in range(k)], dtype=bool)
            v_cache[bits] = _value(mask)

        for i in range(k):
            bit_i = 1 << i
            phi_i = 0.0
            for bits in range(n_subsets):
                if bits & bit_i:
                    continue
                s_size = bits.bit_count()
                coeff = (fact_cache[s_size] * fact_cache[k - s_size - 1]) / fact_k
                phi_i += coeff * (v_cache[bits | bit_i] - v_cache[bits])
            shapley_vals[i] = phi_i
    else:
        method = "monte_carlo"
        rng = np.random.default_rng(seed)
        n_samples = max(1, int(mc_samples))
        for _ in range(n_samples):
            perm = rng.permutation(k)
            mask = np.zeros(k, dtype=bool)
            v_prev = baseline
            for idx in perm:
                mask[idx] = True
                v_curr = _value(mask)
                shapley_vals[idx] += v_curr - v_prev
                v_prev = v_curr
        shapley_vals /= float(n_samples)

    delta = total_score - baseline
    rows = []
    for i, f in enumerate(factors):
        sv = float(shapley_vals[i])
        share = (100.0 * sv / delta) if abs(delta) > 1e-12 else 0.0
        rows.append(
            {
                "entity_id": entity_id,
                "factor_id": f["factor_id"],
                "factor_type": f["factor_type"],
                "factor_subtype": f["factor_subtype"],
                "label": f["label"],
                "shapley_value": sv,
                "share_pct": share,
                "baseline": float(baseline),
                "total_score": float(total_score),
                "method": method,
            }
        )

    out_df = pd.DataFrame(rows, columns=_OUTPUT_COLUMNS)
    return out_df.sort_values("shapley_value", ascending=False).reset_index(drop=True)
