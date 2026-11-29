"""Fellegi-Sunter-inspired probabilistic entity resolution with inverse-frequency address weighting."""

from __future__ import annotations

import math
import re
from collections import Counter

import pandas as pd
from rapidfuzz import fuzz

from fin_investigator.models.schemas import ReviewStatus, SameAsEdge

_LEGAL_SUFFIXES = re.compile(
    r"\b(holdings|holding|group|international|intl|llc|ltd|limited|inc|incorporated|corp|corporation|company|private|pvt|opc|gmbh|plc|sa|bv|ag|co|lp|llp)\b"
)
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")


def normalize_name(name: str) -> str:
    """Normalize organization or person name for comparison."""
    cleaned = _NON_ALNUM.sub(" ", name.lower())
    cleaned = _LEGAL_SUFFIXES.sub(" ", cleaned)
    return " ".join(cleaned.split())


def _clean_str(val: object) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip().lower()
    return s if s else None


def resolve_entities(
    entities_df: pd.DataFrame,
    min_score: float = 0.65,
) -> list[SameAsEdge]:
    """Compare entity pairs and emit reversible SameAsEdge candidates.

    Addresses are weighted by inverse document frequency (1 / log2(1 + freq))
    so registered-agent / virtual-office addresses shared by many entities
    contribute little weight.
    """
    if entities_df.empty or len(entities_df) < 2:
        return []

    records = entities_df.to_dict(orient="records")
    addr_counts = Counter(
        _clean_str(r.get("address")) for r in records if _clean_str(r.get("address")) is not None
    )

    edges: list[SameAsEdge] = []
    n = len(records)
    for i in range(n):
        a = records[i]
        for j in range(i + 1, n):
            b = records[j]
            if a.get("entity_type") != b.get("entity_type"):
                continue

            score = 0.0
            reasons: list[str] = []
            exact_reg = False
            exact_tax = False
            name_sim = 0.0

            # Exact registry / tax / bank identifiers
            reg_a, reg_b = _clean_str(a.get("registration_number")), _clean_str(
                b.get("registration_number")
            )
            if reg_a and reg_b and reg_a == reg_b:
                score += 0.55
                exact_reg = True
                reasons.append(f"exact_registration_number:{reg_a}")

            tax_a, tax_b = _clean_str(a.get("tax_id")), _clean_str(b.get("tax_id"))
            if tax_a and tax_b and tax_a == tax_b:
                score += 0.45
                exact_tax = True
                reasons.append(f"exact_tax_id:{tax_a}")

            bank_a, bank_b = _clean_str(a.get("bank_account")), _clean_str(b.get("bank_account"))
            if bank_a and bank_b and bank_a == bank_b:
                score += 0.40
                reasons.append(f"shared_bank_account:{bank_a}")

            phone_a, phone_b = _clean_str(a.get("phone")), _clean_str(b.get("phone"))
            if phone_a and phone_b and phone_a == phone_b:
                score += 0.25
                reasons.append(f"shared_phone:{phone_a}")

            email_a, email_b = _clean_str(a.get("email")), _clean_str(b.get("email"))
            if email_a and email_b and email_a == email_b:
                score += 0.25
                reasons.append(f"shared_email:{email_a}")

            # Inverse-frequency weighted address match
            addr_a, addr_b = _clean_str(a.get("address")), _clean_str(b.get("address"))
            if addr_a and addr_b and addr_a == addr_b:
                freq = addr_counts[addr_a]
                idf_weight = 0.25 / math.log2(1.0 + freq)
                score += idf_weight
                reasons.append(f"shared_address(freq={freq},w={idf_weight:.2f})")

            # Name similarity via rapidfuzz
            norm_a = normalize_name(str(a.get("name", "")))
            norm_b = normalize_name(str(b.get("name", "")))
            if norm_a and norm_b:
                sim = fuzz.token_sort_ratio(norm_a, norm_b) / 100.0
                name_sim = sim
                if sim >= 0.68:
                    name_contrib = 0.65 if sim == 1.0 else 0.45 * sim
                    score += name_contrib
                    reasons.append(f"name_similarity={sim:.2f}")

            jur_a, jur_b = _clean_str(a.get("jurisdiction")), _clean_str(b.get("jurisdiction"))
            same_jur = bool(jur_a and jur_b and jur_a == jur_b)

            score = min(1.0, round(score, 4))
            if score >= min_score and reasons:
                auto_approve = (
                    score >= 0.90
                    or exact_reg
                    or exact_tax
                    or (name_sim == 1.0 and same_jur)
                )
                edges.append(
                    SameAsEdge(
                        entity_id_a=str(a["entity_id"]),
                        entity_id_b=str(b["entity_id"]),
                        match_score=score,
                        match_reasons=reasons,
                        review_status=ReviewStatus.APPROVED if auto_approve else ReviewStatus.PENDING,
                    )
                )

    edges.sort(key=lambda e: e.match_score, reverse=True)
    return edges
