"""CM-THF Gene Extractor: sentence-level filing footnote diffing and document metadata/stylometric gene extraction."""

from __future__ import annotations

import difflib
import hashlib
import re
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from fin_investigator.models.schemas import CrossModalClaim

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_PDF_DATE_RE = re.compile(r"D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?")

_RELATED_PARTY_KEYWORDS = (
    "related party",
    "related-party",
    "affiliate",
    "affiliates",
    "key management",
    "controlling shareholder",
    "intercompany",
    "common control",
    "beneficial owner",
    "executive officer",
    "family member",
)

_POLICY_SHIFT_KEYWORDS = (
    "accounting policy",
    "revenue recognition",
    "asc 606",
    "ifrs 15",
    "depreciation",
    "amortization",
    "change in accounting",
    "restatement",
    "restated",
    "reclassified",
    "fair value",
    "impairment",
    "going concern",
    "material weakness",
    "significant estimate",
    "audit committee",
    "auditor",
)


def _split_sentences(text: str) -> list[str]:
    """Split narrative/footnote text into cleaned sentences."""
    if not text:
        return []
    raw_parts = _SENTENCE_SPLIT_RE.split(text.strip())
    out: list[str] = []
    for part in raw_parts:
        cleaned = _WHITESPACE_RE.sub(" ", part).strip()
        if len(cleaned) >= 15 and len(_WORD_RE.findall(cleaned)) >= 3:
            out.append(cleaned)
    return out


def _norm_sentence(sentence: str) -> str:
    return _WHITESPACE_RE.sub(" ", sentence.lower()).strip()


def _classify_footnote_metric(sentence_lower: str, is_added: bool) -> str:
    if any(kw in sentence_lower for kw in _RELATED_PARTY_KEYWORDS):
        return "footnote_related_party_change"
    if any(kw in sentence_lower for kw in _POLICY_SHIFT_KEYWORDS):
        return "footnote_policy_shift"
    return "footnote_narrative_addition" if is_added else "footnote_narrative_removal"


def diff_filing_footnotes(
    curr_text: str,
    prev_text: str,
    entity_id: str,
    period_start: date | None = None,
    period_end: date | None = None,
    source_doc_id: str = "manual",
    max_claims: int = 50,
) -> list[CrossModalClaim]:
    """Perform sentence-level footnote/narrative diffing to detect policy shifts, related-party notes, and additions/removals."""
    curr_sentences = _split_sentences(curr_text)
    prev_sentences = _split_sentences(prev_text)
    if not curr_sentences and not prev_sentences:
        return []

    curr_norm_map: dict[str, str] = {}
    for s in curr_sentences:
        curr_norm_map.setdefault(_norm_sentence(s), s)

    prev_norm_map: dict[str, str] = {}
    for s in prev_sentences:
        prev_norm_map.setdefault(_norm_sentence(s), s)

    added_keys = [k for k in curr_norm_map if k not in prev_norm_map]
    removed_keys = [k for k in prev_norm_map if k not in curr_norm_map]

    if not added_keys and not removed_keys:
        return []

    claims: list[CrossModalClaim] = []

    # Prioritize policy shifts and related-party changes before general narrative diffs.
    def _priority(item: tuple[str, bool, str]) -> tuple[int, str]:
        metric, _, key = item
        if metric in ("footnote_policy_shift", "footnote_related_party_change"):
            return (0, key)
        return (1, key)

    candidates: list[tuple[str, bool, str]] = []
    for k in added_keys:
        candidates.append((_classify_footnote_metric(k, is_added=True), True, k))
    for k in removed_keys:
        candidates.append((_classify_footnote_metric(k, is_added=False), False, k))
    candidates.sort(key=_priority)

    for metric, is_added, norm_key in candidates[:max_claims]:
        orig = curr_norm_map[norm_key] if is_added else prev_norm_map[norm_key]
        tag = "ADDED" if is_added else "REMOVED"
        claims.append(
            CrossModalClaim(
                entity_id=entity_id,
                modality="FILING_CLAIM",
                claim_metric=metric,
                claim_value=1.0 if is_added else -1.0,
                period_start=period_start,
                period_end=period_end,
                text_excerpt=f"[{tag}] {orig[:280]}",
                source_doc_id=source_doc_id,
            )
        )

    # Emit an aggregate narrative divergence ratio claim for cross-modal scoring.
    ratio = difflib.SequenceMatcher(
        None,
        [_norm_sentence(s) for s in prev_sentences],
        [_norm_sentence(s) for s in curr_sentences],
    ).ratio()
    divergence = round(max(0.0, min(1.0, 1.0 - ratio)), 4)
    claims.append(
        CrossModalClaim(
            entity_id=entity_id,
            modality="FILING_CLAIM",
            claim_metric="footnote_diff_ratio",
            claim_value=divergence,
            period_start=period_start,
            period_end=period_end,
            text_excerpt=f"added={len(added_keys)}, removed={len(removed_keys)}, divergence={divergence:.4f}",
            source_doc_id=source_doc_id,
        )
    )
    return claims


def _parse_doc_timestamp(raw_val: Any) -> datetime | None:
    """Parse ISO strings, datetime/date objects, or PDF D:YYYYMMDDHHmmSS dates into UTC datetime."""
    if raw_val is None:
        return None
    if isinstance(raw_val, datetime):
        return raw_val if raw_val.tzinfo else raw_val.replace(tzinfo=timezone.utc)
    if isinstance(raw_val, date):
        return datetime(raw_val.year, raw_val.month, raw_val.day, tzinfo=timezone.utc)

    s = str(raw_val).strip()
    if not s:
        return None

    m = _PDF_DATE_RE.search(s)
    if m:
        try:
            year = int(m.group(1))
            month = int(m.group(2) or 1)
            day = int(m.group(3) or 1)
            hour = int(m.group(4) or 0)
            minute = int(m.group(5) or 0)
            second = int(m.group(6) or 0)
            return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
        except ValueError:
            pass

    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass

    try:
        d = date.fromisoformat(s[:10])
        return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    except ValueError:
        return None


def _scan_raw_pdf_metadata(raw_bytes: bytes) -> dict[str, str]:
    """Lightweight regex extraction of PDF Info dictionary fields without external PDF dependencies."""
    head = raw_bytes[:65536] + raw_bytes[-65536:] if len(raw_bytes) > 131072 else raw_bytes
    text = head.decode("latin-1", errors="ignore")
    extracted: dict[str, str] = {}
    for field in ("Author", "Creator", "Producer", "CreationDate"):
        match = re.search(rf"/{field}\s*\(([^){{}}]{{1,200}})\)", text)
        if match:
            extracted[field.lower()] = match.group(1).strip()
    return extracted


def _stylometric_fingerprint(text: str) -> tuple[str, float, float, float]:
    """Compute a lightweight lexical/stylometric fingerprint for a document body."""
    words = _WORD_RE.findall(text.lower())
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    non_empty_sents = [s for s in sentences if s.strip()]
    if not words:
        return ("", 0.0, 0.0, 0.0)

    avg_word_len = sum(len(w) for w in words) / len(words)
    avg_sent_len = len(words) / max(1, len(non_empty_sents))
    ttr = len(set(words)) / len(words)

    # Quantize features into a stable template bucket + top-word signature hash.
    freq: dict[str, int] = defaultdict(int)
    for w in words:
        if len(w) >= 3:
            freq[w] += 1
    top_words = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:12]]
    sig_payload = f"{round(avg_word_len, 1)}|{round(avg_sent_len / 5.0) * 5}|{round(ttr, 2)}|{','.join(top_words)}"
    style_hash = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:12]
    return (style_hash, avg_word_len, avg_sent_len, ttr)


def extract_document_genes(documents: list[dict[str, Any]]) -> list[CrossModalClaim]:
    """Extract PDF/doc author IDs, creator software versions, creation timestamp clusters, and stylometric fingerprints.

    Flags distinct entities whose documents share the same author, software template, timestamp cluster, or style hash.
    """
    claims: list[CrossModalClaim] = []
    # Track attribute_key -> {entity_id: list[(doc_id, label)]}
    shared_index: dict[str, dict[str, str]] = defaultdict(dict)

    for doc in documents:
        if not isinstance(doc, dict):
            continue

        entity_id = str(doc.get("entity_id") or "unknown").strip() or "unknown"
        doc_id = str(doc.get("source_doc_id") or doc.get("doc_id") or doc.get("source_id") or "manual").strip()

        raw_pdf_meta: dict[str, str] = {}
        if isinstance(doc.get("raw_bytes"), (bytes, bytearray)):
            raw_pdf_meta = _scan_raw_pdf_metadata(bytes(doc["raw_bytes"]))
        elif doc.get("path"):
            p = Path(str(doc["path"]))
            if p.is_file():
                try:
                    raw_pdf_meta = _scan_raw_pdf_metadata(p.read_bytes())
                except OSError:
                    pass

        author = str(
            doc.get("author")
            or doc.get("Author")
            or raw_pdf_meta.get("author")
            or ""
        ).strip()
        software = str(
            doc.get("creator_software")
            or doc.get("software")
            or doc.get("producer")
            or doc.get("Producer")
            or doc.get("creator")
            or doc.get("Creator")
            or raw_pdf_meta.get("producer")
            or raw_pdf_meta.get("creator")
            or ""
        ).strip()
        raw_ts = (
            doc.get("creation_date")
            or doc.get("CreationDate")
            or doc.get("created_at")
            or doc.get("timestamp")
            or raw_pdf_meta.get("creationdate")
        )
        dt = _parse_doc_timestamp(raw_ts)
        body_text = str(doc.get("text") or doc.get("content") or doc.get("body") or "").strip()

        if author:
            author_norm = _WHITESPACE_RE.sub(" ", author.lower())
            claims.append(
                CrossModalClaim(
                    entity_id=entity_id,
                    modality="DOC_METADATA",
                    claim_metric="doc_author_id",
                    claim_value=1.0,
                    period_start=dt.date() if dt else None,
                    period_end=dt.date() if dt else None,
                    text_excerpt=f"author={author_norm}",
                    source_doc_id=doc_id,
                )
            )
            shared_index[f"author:{author_norm}"][entity_id] = doc_id

        if software:
            sw_norm = _WHITESPACE_RE.sub(" ", software.lower())
            claims.append(
                CrossModalClaim(
                    entity_id=entity_id,
                    modality="DOC_METADATA",
                    claim_metric="doc_creator_software",
                    claim_value=1.0,
                    period_start=dt.date() if dt else None,
                    period_end=dt.date() if dt else None,
                    text_excerpt=f"software={sw_norm}",
                    source_doc_id=doc_id,
                )
            )
            shared_index[f"software:{sw_norm}"][entity_id] = doc_id

        if dt is not None:
            bucket = dt.strftime("%Y-%m-%dT%H")
            claims.append(
                CrossModalClaim(
                    entity_id=entity_id,
                    modality="DOC_METADATA",
                    claim_metric="doc_creation_timestamp",
                    claim_value=round(dt.timestamp(), 2),
                    period_start=dt.date(),
                    period_end=dt.date(),
                    text_excerpt=f"created_at={dt.isoformat()} | bucket={bucket}",
                    source_doc_id=doc_id,
                )
            )
            shared_index[f"ts_bucket:{bucket}"][entity_id] = doc_id

        if body_text:
            style_hash, avg_word_len, avg_sent_len, ttr = _stylometric_fingerprint(body_text)
            if style_hash:
                claims.append(
                    CrossModalClaim(
                        entity_id=entity_id,
                        modality="DOC_METADATA",
                        claim_metric="doc_stylometric_fingerprint",
                        claim_value=round(avg_word_len, 4),
                        period_start=dt.date() if dt else None,
                        period_end=dt.date() if dt else None,
                        text_excerpt=f"style_hash={style_hash} | avg_sent_len={avg_sent_len:.1f} | ttr={ttr:.3f}",
                        source_doc_id=doc_id,
                    )
                )
                shared_index[f"style:{style_hash}"][entity_id] = doc_id

    # Emit shared template flags whenever >= 2 distinct entities share a document gene.
    for attr_key, entity_docs in sorted(shared_index.items()):
        if len(entity_docs) >= 2:
            members = sorted(entity_docs.keys())
            for eid in members:
                claims.append(
                    CrossModalClaim(
                        entity_id=eid,
                        modality="DOC_METADATA",
                        claim_metric="shared_doc_template_flag",
                        claim_value=float(len(members)),
                        text_excerpt=f"shared={attr_key} | entities={','.join(members)}",
                        source_doc_id=entity_docs[eid],
                    )
                )

    return claims
