"""Domain I: Financial statement forensics (Beneish M-Score and Altman Z-Score)."""

from __future__ import annotations

from typing import Any

from fin_investigator.models.schemas import Alert, EvidenceTier


def compute_beneish_m_score(curr: dict[str, float], prev: dict[str, float]) -> dict[str, Any]:
    """Compute Beneish (1999) 8-variable M-Score for earnings manipulation screening.

    Required keys in curr and prev:
      receivables, sales, cogs, current_assets, ppe, total_assets,
      depreciation, sga, total_debt, net_income, cfo
    """
    def _div(a: float, b: float, default: float = 1.0) -> float:
        return a / b if b not in (0.0, None) else default

    dsri = _div(
        _div(curr["receivables"], curr["sales"], 0.0),
        _div(prev["receivables"], prev["sales"], 1.0),
        1.0,
    )
    gm_prev = _div(prev["sales"] - prev["cogs"], prev["sales"], 0.3)
    gm_curr = _div(curr["sales"] - curr["cogs"], curr["sales"], 0.3)
    gmi = _div(gm_prev, gm_curr, 1.0)

    aq_curr = 1.0 - _div(curr["current_assets"] + curr["ppe"], curr["total_assets"], 1.0)
    aq_prev = 1.0 - _div(prev["current_assets"] + prev["ppe"], prev["total_assets"], 1.0)
    aqi = _div(aq_curr, aq_prev, 1.0)

    sgi = _div(curr["sales"], prev["sales"], 1.0)

    dep_prev = _div(prev["depreciation"], prev["depreciation"] + prev["ppe"], 0.1)
    dep_curr = _div(curr["depreciation"], curr["depreciation"] + curr["ppe"], 0.1)
    depi = _div(dep_prev, dep_curr, 1.0)

    sgai = _div(
        _div(curr["sga"], curr["sales"], 0.0),
        _div(prev["sga"], prev["sales"], 1.0),
        1.0,
    )
    lvgi = _div(
        _div(curr["total_debt"], curr["total_assets"], 0.0),
        _div(prev["total_debt"], prev["total_assets"], 1.0),
        1.0,
    )
    tata = _div(curr["net_income"] - curr["cfo"], curr["total_assets"], 0.0)

    m_score = (
        -4.84
        + 0.920 * dsri
        + 0.528 * gmi
        + 0.404 * aqi
        + 0.892 * sgi
        + 0.115 * depi
        - 0.172 * sgai
        + 4.679 * tata
        - 0.327 * lvgi
    )
    return {
        "m_score": round(m_score, 4),
        "flag_manipulation": m_score > -1.78,
        "indices": {
            "DSRI": round(dsri, 3),
            "GMI": round(gmi, 3),
            "AQI": round(aqi, 3),
            "SGI": round(sgi, 3),
            "DEPI": round(depi, 3),
            "SGAI": round(sgai, 3),
            "LVGI": round(lvgi, 3),
            "TATA": round(tata, 4),
        },
    }


def compute_altman_z_score(fin: dict[str, float]) -> dict[str, Any]:
    """Compute Altman Z-Score for corporate financial distress."""
    ta = fin.get("total_assets") or 1.0
    tl = fin.get("total_liabilities") or 1.0
    x1 = (fin.get("working_capital", 0.0)) / ta
    x2 = (fin.get("retained_earnings", 0.0)) / ta
    x3 = (fin.get("ebit", 0.0)) / ta
    x4 = (fin.get("market_cap", 0.0)) / tl
    x5 = (fin.get("sales", 0.0)) / ta
    z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5
    zone = "Distress" if z < 1.81 else ("Grey" if z <= 2.99 else "Safe")
    return {"z_score": round(z, 4), "zone": zone}


def evaluate_statement_alert(entity_id: str, company_name: str, beneish_res: dict[str, Any]) -> Alert | None:
    """Create a Domain I alert if Beneish M-Score exceeds -1.78."""
    if not beneish_res.get("flag_manipulation"):
        return None
    m = beneish_res["m_score"]
    return Alert(
        pattern_code="I",
        hypothesis_id="H_BENEISH_M_SCORE",
        title=f"Earnings manipulation indicator (Beneish M={m:.2f}): {company_name}",
        summary=f"M-Score={m:.2f} (> -1.78 threshold). Indices: {beneish_res['indices']}",
        entity_ids=[entity_id],
        evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
        score=min(1.0, round(0.65 + 0.1 * max(0.0, m + 1.78), 4)),
        p_value=0.03,
        legal_relevance="Beneish M-Score earnings quality indicator (Domain I).",
        caveats=["M&A, rapid organic growth, or accounting standard transitions can elevate M-Score."],
    )
