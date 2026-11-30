"""CM-THF: Cross-modal contradiction detection across filings, tenders, and independent proxies."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd

from fin_investigator.models.schemas import Alert, ContradictionFinding, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup, parse_date_safe


def _clean_str(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("", "nan", "none", "null") else s


def _safe_float(val: object) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        f = float(val)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _calibrated_p_value(divergence_score: float) -> float:
    """Map divergence_score in [0, 1] to a calibrated pseudo-p-value in (0, 1]."""
    d = max(0.0, min(1.0, divergence_score))
    return round(float(max(0.001, min(1.0, np.exp(-4.5 * d)))), 6)


def _compute_trade_growth(trade_df: pd.DataFrame | None, entity_id: str) -> float | None:
    """Compute chronological second-half vs first-half trade value growth for an entity."""
    if trade_df is None or trade_df.empty:
        return None
    mask = pd.Series(False, index=trade_df.index)
    for col in ("supplier_entity_id", "buyer_entity_id"):
        if col in trade_df.columns:
            mask = mask | (trade_df[col].astype(str) == entity_id)
    sub = trade_df[mask].copy()
    if len(sub) < 2 or "doc_date" not in sub.columns:
        return None

    # Prefer physical shipping/receipt docs when available
    if "doc_type" in sub.columns:
        phys = sub[sub["doc_type"].astype(str).isin(["bill_of_lading", "goods_receipt"])]
        if len(phys) >= 2:
            sub = phys

    sub["_dt"] = sub["doc_date"].apply(parse_date_safe)
    sub = sub.dropna(subset=["_dt"]).sort_values("_dt")
    if len(sub) < 2:
        return None

    val_col = "total_value_usd" if "total_value_usd" in sub.columns else "quantity"
    if val_col not in sub.columns:
        return None

    mid = len(sub) // 2
    first_sum = float(sub.iloc[:mid][val_col].astype(float).sum())
    second_sum = float(sub.iloc[mid:][val_col].astype(float).sum())
    if first_sum <= 0:
        return 0.0 if second_sum <= 0 else 1.0
    return (second_sum - first_sum) / first_sum


def _compute_fs_max_ratio_jump(
    fs_df: pd.DataFrame | None, entity_id: str
) -> tuple[float, str, str] | None:
    """Return (max_ratio_jump, statement_id, detail) across consecutive fiscal years."""
    if fs_df is None or fs_df.empty or "entity_id" not in fs_df.columns:
        return None
    sub = fs_df[fs_df["entity_id"].astype(str) == entity_id].copy()
    if len(sub) < 2 or "fiscal_year" not in sub.columns:
        return None
    sub = sub.sort_values("fiscal_year")

    best_jump = 0.0
    best_stmt_id = str(sub.iloc[-1].get("statement_id", f"fs_{entity_id}"))
    best_detail = ""

    for i in range(1, len(sub)):
        prev = sub.iloc[i - 1]
        curr = sub.iloc[i]
        prev_sales = max(abs(float(prev.get("sales", 0.0) or 0.0)), 1e-6)
        curr_sales = max(abs(float(curr.get("sales", 0.0) or 0.0)), 1e-6)

        ratios = [
            (
                "receivables/sales",
                float(prev.get("receivables", 0.0) or 0.0) / prev_sales,
                float(curr.get("receivables", 0.0) or 0.0) / curr_sales,
            ),
            (
                "cogs/sales",
                float(prev.get("cogs", 0.0) or 0.0) / prev_sales,
                float(curr.get("cogs", 0.0) or 0.0) / curr_sales,
            ),
            (
                "sga/sales",
                float(prev.get("sga", 0.0) or 0.0) / prev_sales,
                float(curr.get("sga", 0.0) or 0.0) / curr_sales,
            ),
            (
                "net_margin",
                float(prev.get("net_income", 0.0) or 0.0) / prev_sales,
                float(curr.get("net_income", 0.0) or 0.0) / curr_sales,
            ),
        ]
        for rname, r0, r1 in ratios:
            jump = abs(r1 - r0)
            if jump > best_jump:
                best_jump = jump
                best_stmt_id = str(curr.get("statement_id", f"fs_{entity_id}"))
                best_detail = f"{rname} shifted {r0:.2f} -> {r1:.2f} (FY{curr.get('fiscal_year')})"

    if best_jump <= 0:
        return None
    return best_jump, best_stmt_id, best_detail


def detect_cross_modal_contradictions(
    entities_df: pd.DataFrame,
    claims_df: pd.DataFrame,
    trade_df: pd.DataFrame | None = None,
    tenders_df: pd.DataFrame | None = None,
    fs_df: pd.DataFrame | None = None,
) -> tuple[list[Alert], list[ContradictionFinding], pd.DataFrame]:
    """Detect contradictions between filing/tender claims and independent operational proxies."""
    entity_lookup = build_entity_lookup(entities_df)
    findings: list[ContradictionFinding] = []
    alerts: list[Alert] = []
    rows_out: list[dict] = []

    has_claims = not claims_df.empty and "entity_id" in claims_df.columns and "modality" in claims_df.columns
    claims_by_entity: dict[str, pd.DataFrame] = {}
    if has_claims:
        for eid, grp in claims_df.groupby(claims_df["entity_id"].astype(str)):
            claims_by_entity[str(eid)] = grp

    all_eids = sorted(set(entity_lookup.keys()) | set(claims_by_entity.keys()))

    def _record_finding(
        entity_id: str,
        claim_a_id: str,
        claim_b_id: str,
        contradiction_type: str,
        divergence_score: float,
        explanation: str,
        source_ids: list[str],
    ) -> None:
        div = round(max(0.0, min(1.0, divergence_score)), 4)
        pval = _calibrated_p_value(div)
        cf = ContradictionFinding(
            finding_id=f"cf_{uuid4().hex[:12]}",
            entity_id=entity_id,
            claim_a_id=claim_a_id,
            claim_b_id=claim_b_id,
            contradiction_type=contradiction_type,
            divergence_score=div,
            p_value=pval,
            explanation=explanation,
        )
        findings.append(cf)
        ename = entity_lookup.get(entity_id, {}).get("name", entity_id)
        rows_out.append(
            {
                "finding_id": cf.finding_id,
                "entity_id": entity_id,
                "entity_name": ename,
                "claim_a_id": claim_a_id,
                "claim_b_id": claim_b_id,
                "contradiction_type": contradiction_type,
                "divergence_score": div,
                "p_value": pval,
                "explanation": explanation,
            }
        )
        alerts.append(
            Alert(
                pattern_code="T_CONTRA",
                hypothesis_id="H_CMTHF_CONTRADICTION",
                title=f"Cross-modal contradiction ({contradiction_type}): {ename}",
                summary=explanation,
                entity_ids=[entity_id],
                evidence_tier=EvidenceTier.CORROBORATED,
                source_ids=sorted({s for s in source_ids if s}) or ["manual"],
                score=div,
                p_value=pval,
                legal_relevance="Cross-modal factual inconsistency indicator (CM-THF).",
                caveats=[
                    "Timing lags, inventory drawdowns, or subcontracted labor can partially explain proxy divergence."
                ],
            )
        )

    for eid in all_eids:
        e_claims = claims_by_entity.get(eid, pd.DataFrame())
        ent_row = entity_lookup.get(eid, {})
        emp_count = _safe_float(ent_row.get("employee_count"))

        # 1. Revenue / export growth vs flat/declining shipping or trade proxy
        if not e_claims.empty:
            filing_growth_claims = e_claims[
                (e_claims["modality"].astype(str).isin(["FILING_CLAIM", "TENDER_CLAIM"]))
                & (
                    e_claims["claim_metric"]
                    .astype(str)
                    .str.lower()
                    .str.contains("revenue|export|sales|growth", regex=True)
                )
            ]
            ship_proxies = e_claims[e_claims["modality"].astype(str) == "SHIPPING_PROXY"]
            trade_growth = _compute_trade_growth(trade_df, eid)

            for _, fc in filing_growth_claims.iterrows():
                f_val = _safe_float(fc.get("claim_value"))
                if f_val is None or f_val < 0.10:
                    continue
                fc_id = str(fc.get("claim_id", f"cmc_{eid}"))
                fc_src = _clean_str(fc.get("source_doc_id")) or "manual"
                matched_proxy = False

                for _, sp in ship_proxies.iterrows():
                    s_val = _safe_float(sp.get("claim_value"))
                    if s_val is not None and s_val <= 0.02:
                        gap = abs(f_val - s_val) / max(abs(f_val), 1.0)
                        div = min(1.0, 0.45 + 0.50 * min(1.0, gap))
                        _record_finding(
                            entity_id=eid,
                            claim_a_id=fc_id,
                            claim_b_id=str(sp.get("claim_id", f"ship_{eid}")),
                            contradiction_type="REVENUE_SHIPPING_DIVERGENCE",
                            divergence_score=div,
                            explanation=(
                                f"Claimed {fc.get('claim_metric')}={f_val:.2f} contradicts "
                                f"SHIPPING_PROXY ({sp.get('claim_metric')}={s_val:.2f})."
                            ),
                            source_ids=[fc_src, _clean_str(sp.get("source_doc_id"))],
                        )
                        matched_proxy = True

                if not matched_proxy and trade_growth is not None and trade_growth <= 0.02:
                    gap = abs(f_val - trade_growth) / max(abs(f_val), 1.0)
                    div = min(1.0, 0.45 + 0.50 * min(1.0, gap))
                    _record_finding(
                        entity_id=eid,
                        claim_a_id=fc_id,
                        claim_b_id=f"trade_{eid}",
                        contradiction_type="REVENUE_SHIPPING_DIVERGENCE",
                        divergence_score=div,
                        explanation=(
                            f"Claimed {fc.get('claim_metric')}={f_val:.2f} contradicts "
                            f"observed trade trajectory ({trade_growth:.2f})."
                        ),
                        source_ids=[fc_src],
                    )

        # 2. Tender/contract capacity vs minimal WORKFORCE_PROXY / employee_count <= 2
        wf_val: float | None = None
        wf_id = f"entity_{eid}"
        wf_src = _clean_str(ent_row.get("source_id")) or "manual"

        if not e_claims.empty:
            wf_claims = e_claims[e_claims["modality"].astype(str) == "WORKFORCE_PROXY"]
            for _, wc in wf_claims.iterrows():
                v = _safe_float(wc.get("claim_value"))
                if v is not None and (wf_val is None or v < wf_val):
                    wf_val = v
                    wf_id = str(wc.get("claim_id", wf_id))
                    wf_src = _clean_str(wc.get("source_doc_id")) or wf_src

        if emp_count is not None and (wf_val is None or emp_count < wf_val):
            wf_val = emp_count
            wf_id = f"entity_{eid}"

        capacity_flagged = False
        if wf_val is not None and wf_val <= 2.0:
            if not e_claims.empty:
                tender_claims = e_claims[
                    (e_claims["modality"].astype(str) == "TENDER_CLAIM")
                    | (
                        e_claims["claim_metric"]
                        .astype(str)
                        .str.lower()
                        .str.contains("capacity|tender|contract|headcount|workforce|staff", regex=True)
                        & e_claims["modality"].astype(str).isin(["FILING_CLAIM", "TENDER_CLAIM"])
                    )
                ]
                for _, tc in tender_claims.iterrows():
                    t_val = _safe_float(tc.get("claim_value"))
                    if t_val is not None and t_val < 5.0:
                        continue
                    div = min(1.0, 0.70 + (0.20 if wf_val <= 1.0 else 0.10))
                    _record_finding(
                        entity_id=eid,
                        claim_a_id=str(tc.get("claim_id", f"tender_{eid}")),
                        claim_b_id=wf_id,
                        contradiction_type="CAPACITY_WORKFORCE_MISMATCH",
                        divergence_score=div,
                        explanation=(
                            f"Tender/contract capacity claim ({tc.get('claim_metric')}={t_val}) "
                            f"contradicts minimal workforce ({wf_val:.0f} employees)."
                        ),
                        source_ids=[_clean_str(tc.get("source_doc_id")), wf_src],
                    )
                    capacity_flagged = True

            if not capacity_flagged and tenders_df is not None and not tenders_df.empty:
                if "winner_entity_id" in tenders_df.columns and "final_value_usd" in tenders_df.columns:
                    won = tenders_df[
                        (tenders_df["winner_entity_id"].astype(str) == eid)
                        & (tenders_df["final_value_usd"].astype(float) >= 100_000.0)
                    ]
                    if not won.empty:
                        top_t = won.sort_values("final_value_usd", ascending=False).iloc[0]
                        val_usd = float(top_t["final_value_usd"])
                        div = min(1.0, 0.70 + 0.15 * min(1.0, val_usd / 1_000_000.0))
                        _record_finding(
                            entity_id=eid,
                            claim_a_id=f"tender_{top_t.get('tender_id', eid)}",
                            claim_b_id=wf_id,
                            contradiction_type="CAPACITY_WORKFORCE_MISMATCH",
                            divergence_score=div,
                            explanation=(
                                f"Awarded ${val_usd:,.0f} procurement contract despite minimal "
                                f"workforce ({wf_val:.0f} employees)."
                            ),
                            source_ids=[_clean_str(top_t.get("source_id")), wf_src],
                        )

        # 3. Footnote policy-shift / omission paired with financial statement ratio jumps
        if not e_claims.empty:
            fn_claims = e_claims[
                e_claims["modality"].astype(str).isin(["FILING_CLAIM", "DOC_METADATA", "FOOTNOTE_CLAIM"])
                & (
                    e_claims["claim_metric"]
                    .astype(str)
                    .str.lower()
                    .str.contains("policy|footnote|omission|restatement|reclassif|accounting", regex=True)
                    | e_claims["text_excerpt"]
                    .astype(str)
                    .str.lower()
                    .str.contains("policy|footnote|omission|omitted|restat|reclassif|accounting", regex=True)
                )
            ]
            if not fn_claims.empty:
                fs_jump = _compute_fs_max_ratio_jump(fs_df, eid)
                if fs_jump is not None and fs_jump[0] >= 0.10:
                    jump_val, stmt_id, detail = fs_jump
                    fc = fn_claims.iloc[0]
                    div = min(1.0, 0.45 + 0.55 * min(1.0, jump_val / 0.50))
                    _record_finding(
                        entity_id=eid,
                        claim_a_id=str(fc.get("claim_id", f"fn_{eid}")),
                        claim_b_id=f"fs_{stmt_id}",
                        contradiction_type="FOOTNOTE_RATIO_JUMP",
                        divergence_score=div,
                        explanation=(
                            f"Footnote policy/omission disclosure ('{fc.get('claim_metric')}') "
                            f"coincides with financial ratio jump ({detail})."
                        ),
                        source_ids=[_clean_str(fc.get("source_doc_id"))],
                    )
                else:
                    # Fallback: check for a paired ratio/margin/receivables jump claim in claims_df
                    ratio_claims = e_claims[
                        e_claims["claim_metric"]
                        .astype(str)
                        .str.lower()
                        .str.contains("ratio|margin|receivable|jump|spike", regex=True)
                    ]
                    for _, rc in ratio_claims.iterrows():
                        r_val = _safe_float(rc.get("claim_value"))
                        if r_val is not None and abs(r_val) >= 0.15:
                            fc = fn_claims.iloc[0]
                            div = min(1.0, 0.45 + 0.55 * min(1.0, abs(r_val) / 0.50))
                            _record_finding(
                                entity_id=eid,
                                claim_a_id=str(fc.get("claim_id", f"fn_{eid}")),
                                claim_b_id=str(rc.get("claim_id", f"rc_{eid}")),
                                contradiction_type="FOOTNOTE_RATIO_JUMP",
                                divergence_score=div,
                                explanation=(
                                    f"Footnote policy/omission disclosure ('{fc.get('claim_metric')}') "
                                    f"paired with {rc.get('claim_metric')}={r_val:.2f}."
                                ),
                                source_ids=[
                                    _clean_str(fc.get("source_doc_id")),
                                    _clean_str(rc.get("source_doc_id")),
                                ],
                            )
                            break

    return alerts, findings, pd.DataFrame(rows_out)
