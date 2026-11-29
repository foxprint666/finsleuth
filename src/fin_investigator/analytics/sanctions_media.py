"""Domain N: Local & OSINT watchlist / sanctions / PEP & adverse-media screening with NFKD transliteration and phonetic matching."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.resolution.entity_resolver import normalize_name

_TRANSLIT_MAP = str.maketrans({
    "ß": "ss",
    "ø": "o",
    "Ø": "O",
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "ł": "l",
    "Ł": "L",
    "đ": "d",
    "Đ": "D",
})

_SOUNDEX_MAP = {
    "B": "1", "F": "1", "P": "1", "V": "1",
    "C": "2", "G": "2", "J": "2", "K": "2", "Q": "2", "S": "2", "X": "2", "Z": "2",
    "D": "3", "T": "3",
    "L": "4",
    "M": "5", "N": "5",
    "R": "6",
}

_ADVERSE_KEYWORDS = (
    "bribery",
    "kickback",
    "money laundering",
    "sanctions",
    "embezzlement",
    "fraud",
    "shell company",
    "bid rigging",
    "tax evasion",
    "corruption",
    "indictment",
    "forfeiture",
    "debarment",
    "terrorist financing",
)


def transliterate_nfkd(text: str) -> str:
    """Apply Unicode NFKD decomposition, strip combining marks, and fold special Latin letters."""
    if not text:
        return ""
    folded = text.translate(_TRANSLIT_MAP)
    nfkd = unicodedata.normalize("NFKD", folded)
    ascii_ish = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_ish).strip()


def _soundex_token(token: str) -> str:
    letters = re.sub(r"[^A-Z]", "", token.upper())
    if not letters:
        return ""
    first = letters[0]
    digits: list[str] = []
    prev_code = _SOUNDEX_MAP.get(first, "")
    for ch in letters[1:]:
        code = _SOUNDEX_MAP.get(ch, "")
        if code and code != prev_code:
            digits.append(code)
        prev_code = code
    return (first + "".join(digits) + "000")[:4]


def phonetic_key(text: str) -> str:
    """Compute a Soundex-based phonetic key across normalized name tokens."""
    norm = normalize_name(transliterate_nfkd(text))
    if not norm:
        return ""
    codes = [_soundex_token(tok) for tok in norm.split()]
    return " ".join(c for c in codes if c)


def screen_entities_against_watchlist(
    entities_df: pd.DataFrame,
    watchlist_df: pd.DataFrame,
    threshold: float = 85.0,
) -> tuple[list[Alert], pd.DataFrame]:
    """Screen investigation entities against a watchlist DataFrame using NFKD, fuzzy, and phonetic matching."""
    if watchlist_df.empty:
        return [], pd.DataFrame()
    if entities_df.empty:
        # Standalone watchlist screening when no entities are loaded yet
        standalone_rows = [
            {"entity_id": str(w.get("entity_id") or w.get("matched_id") or f"WL_{i}"), "name": str(w.get("query_name") or w.get("name") or "")}
            for i, w in enumerate(watchlist_df.to_dict(orient="records"))
            if bool(w.get("is_match", True)) and str(w.get("query_name") or w.get("name") or "").strip()
        ]
        if not standalone_rows:
            return [], pd.DataFrame()
        entities_df = pd.DataFrame(standalone_rows).drop_duplicates(subset=["name"])

    alerts: list[Alert] = []
    matches: list[dict] = []

    watch_rows = watchlist_df.to_dict(orient="records")
    for _, ent in entities_df.iterrows():
        ename = str(ent["name"])
        enorm = normalize_name(transliterate_nfkd(ename))
        ephon = phonetic_key(ename)
        if not enorm:
            continue
        for w in watch_rows:
            wname = str(w.get("name", ""))
            wnorm = normalize_name(transliterate_nfkd(wname))
            wphon = phonetic_key(wname)
            if not wnorm:
                continue
            sim = float(fuzz.token_sort_ratio(enorm, wnorm))
            phon_match = bool(ephon and wphon and ephon == wphon)
            if sim >= threshold or (phon_match and sim >= 65.0):
                eff_sim = max(sim, 88.0) if phon_match else sim
                method = "fuzzy+phonetic" if (sim >= threshold and phon_match) else ("phonetic" if phon_match else "fuzzy_nfkd")
                list_name = str(w.get("list_name", "Watchlist"))
                reason = str(w.get("reason", "Sanctions/PEP/Adverse match"))
                matches.append(
                    {
                        "entity_id": ent["entity_id"],
                        "entity_name": ename,
                        "matched_name": wname,
                        "similarity": round(eff_sim, 1),
                        "match_method": method,
                        "list_name": list_name,
                        "reason": reason,
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="N",
                        hypothesis_id="H_SANCTIONS_PEP_MATCH",
                        title=f"Watchlist match ({eff_sim:.0f}%, {method}): {ename} ~ {wname}",
                        summary=f"Matched {list_name}: {reason}.",
                        entity_ids=[str(ent["entity_id"])],
                        evidence_tier=EvidenceTier.SIMILARITY if eff_sim < 98 else EvidenceTier.CORROBORATED,
                        score=round(eff_sim / 100.0, 4),
                        p_value=0.01 if eff_sim >= 95 else 0.04,
                        legal_relevance="Sanctions / PEP / adverse-media screening hit (verify DOB/jurisdiction/ID).",
                        caveats=["Name similarity alone is insufficient; confirm secondary identifiers before escalation."],
                    )
                )

    return alerts, pd.DataFrame(matches)


def _media_query_matches_entity(enorm: str, q_norm: str) -> bool:
    if not enorm or not q_norm:
        return False
    if enorm == q_norm or enorm in q_norm or q_norm in enorm:
        return True
    return float(fuzz.token_sort_ratio(enorm, q_norm)) >= 80.0


def screen_adverse_media(
    entities_df: pd.DataFrame,
    media_df: pd.DataFrame,
    keywords: tuple[str, ...] = _ADVERSE_KEYWORDS,
) -> tuple[list[Alert], pd.DataFrame]:
    """Screen adverse-media passages/articles for entity mentions co-occurring with risk keywords."""
    if media_df.empty:
        return [], pd.DataFrame()

    existing_norms: list[str] = []
    if not entities_df.empty:
        existing_norms = [
            normalize_name(transliterate_nfkd(str(n)))
            for n in entities_df["name"].dropna().tolist()
        ]
        existing_norms = [n for n in existing_norms if len(n) >= 4]

    if "query" in media_df.columns:
        q_names = [str(q).strip() for q in media_df["query"].dropna().unique() if str(q).strip()]
        unmatched_queries = []
        for idx_q, q in enumerate(q_names):
            q_norm = normalize_name(transliterate_nfkd(q))
            if len(q_norm) < 4:
                continue
            if not any(_media_query_matches_entity(en, q_norm) for en in existing_norms):
                unmatched_queries.append({"entity_id": f"MEDIA_Q_{idx_q}", "name": q})
        if unmatched_queries:
            q_df = pd.DataFrame(unmatched_queries)
            entities_df = q_df if entities_df.empty else pd.concat([entities_df, q_df], ignore_index=True)

    if entities_df.empty:
        return [], pd.DataFrame()

    alerts: list[Alert] = []
    findings: list[dict] = []
    media_rows = media_df.to_dict(orient="records")
    seen_pairs: set[tuple[str, int]] = set()

    for _, ent in entities_df.iterrows():
        ent_id = str(ent["entity_id"])
        ename = str(ent["name"])
        enorm = normalize_name(transliterate_nfkd(ename))
        if len(enorm) < 4:
            continue
        for idx, m in enumerate(media_rows):
            if (ent_id, idx) in seen_pairs:
                continue
            title = str(m.get("title", "") or "")
            body = str(m.get("passage") or m.get("text") or m.get("content") or "")
            combined_raw = f"{title} {body}".strip()
            combined_norm = normalize_name(transliterate_nfkd(combined_raw))
            q_norm = normalize_name(transliterate_nfkd(str(m.get("query") or "")))
            if enorm not in combined_norm and not _media_query_matches_entity(enorm, q_norm):
                continue
            combined_lower = transliterate_nfkd(combined_raw).lower()
            hits = [kw for kw in keywords if kw in combined_lower]
            if not hits:
                continue
            seen_pairs.add((ent_id, idx))
            src = str(
                m.get("source")
                or m.get("doc_id")
                or m.get("domain")
                or m.get("url")
                or m.get("source_id")
                or m.get("mention_id")
                or f"media_{idx}"
            )
            findings.append(
                {
                    "entity_id": str(ent["entity_id"]),
                    "entity_name": ename,
                    "source": src,
                    "matched_keywords": ", ".join(hits),
                    "snippet": combined_raw[:180],
                }
            )
            alerts.append(
                Alert(
                    pattern_code="N",
                    hypothesis_id="H_ADVERSE_MEDIA",
                    title=f"Adverse media hit: {ename} ({', '.join(hits[:3])})",
                    summary=f"Mentioned in {src} alongside risk terms [{', '.join(hits)}]: {combined_raw[:140]}",
                    entity_ids=[str(ent["entity_id"])],
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    score=min(0.95, round(0.55 + 0.10 * len(hits), 4)),
                    p_value=0.03,
                    legal_relevance="Adverse-media AML/KYC screening indicator (Domain N).",
                    caveats=["Co-occurrence of entity name and risk terms requires human context verification."],
                )
            )

    return alerts, pd.DataFrame(findings)
