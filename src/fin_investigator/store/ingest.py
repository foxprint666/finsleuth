"""CSV/JSON ingestion with SHA-256 chain-of-custody hashing."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd

from fin_investigator.models.schemas import (
    Entity,
    EntityType,
    EvidenceTier,
    MoneyRecord,
    MoneyStatus,
    Relationship,
    RelationshipType,
    SourceDocument,
)
from fin_investigator.store.db import ForensicStore


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _opt_str(val: object) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return s if s else None


def _opt_date(val: object) -> date | None:
    s = _opt_str(val)
    if not s:
        return None
    return date.fromisoformat(s[:10])


def ingest_csv_file(
    store: ForensicStore,
    csv_path: str | Path,
    record_kind: str,
    source_id: str | None = None,
    title: str | None = None,
) -> int:
    """Ingest entities, relationships, or money_records from CSV with provenance hashing."""
    path = Path(csv_path)
    digest = sha256_file(path)
    sid = source_id or f"src_{path.stem}_{digest[:8]}"
    store.add_source_documents(
        [
            SourceDocument(
                source_id=sid,
                title=title or path.name,
                source_type="csv_import",
                sha256=digest,
                uri=str(path.resolve()),
            )
        ]
    )

    df = pd.read_csv(path)
    if record_kind == "entities":
        items = [
            Entity(
                entity_id=str(row["entity_id"]),
                name=str(row["name"]),
                entity_type=EntityType(str(row.get("entity_type", "organization"))),
                jurisdiction=_opt_str(row.get("jurisdiction")),
                registration_number=_opt_str(row.get("registration_number")),
                tax_id=_opt_str(row.get("tax_id")),
                address=_opt_str(row.get("address")),
                phone=_opt_str(row.get("phone")),
                email=_opt_str(row.get("email")),
                bank_account=_opt_str(row.get("bank_account")),
                incorporation_date=_opt_date(row.get("incorporation_date")),
                is_dormant=bool(row.get("is_dormant", False)),
                expected_intermediary=bool(row.get("expected_intermediary", False)),
                source_id=sid,
                evidence_tier=EvidenceTier(str(row.get("evidence_tier", "Documented"))),
            )
            for _, row in df.iterrows()
        ]
        store.add_entities(items)
        return len(items)

    if record_kind == "relationships":
        items_r = [
            Relationship(
                rel_id=_opt_str(row.get("rel_id")) or f"rel_{idx}",
                source_entity_id=str(row["source_entity_id"]),
                target_entity_id=str(row["target_entity_id"]),
                rel_type=RelationshipType(str(row["rel_type"])),
                ownership_pct=float(row["ownership_pct"])
                if pd.notna(row.get("ownership_pct"))
                else None,
                role=_opt_str(row.get("role")),
                amount_usd=float(row["amount_usd"]) if pd.notna(row.get("amount_usd")) else None,
                event_date=_opt_date(row.get("event_date")),
                reporting_date=_opt_date(row.get("reporting_date")),
                valid_from=_opt_date(row.get("valid_from")),
                valid_to=_opt_date(row.get("valid_to")),
                source_id=_opt_str(row.get("source_id")) or sid,
                evidence_tier=EvidenceTier(str(row.get("evidence_tier", "Documented"))),
                notes=_opt_str(row.get("notes")),
            )
            for idx, row in df.iterrows()
        ]
        store.add_relationships(items_r)
        return len(items_r)

    if record_kind == "money_records":
        items_m = [
            MoneyRecord(
                record_id=_opt_str(row.get("record_id")) or f"mr_{idx}",
                flow_group_id=_opt_str(row.get("flow_group_id")),
                source_entity_id=str(row["source_entity_id"]),
                target_entity_id=str(row["target_entity_id"]),
                status=MoneyStatus(str(row["status"])),
                amount=float(row["amount"]),
                currency=str(row.get("currency", "USD")),
                amount_usd=float(row.get("amount_usd", row["amount"])),
                event_date=_opt_date(row["event_date"]) or date.today(),
                reporting_date=_opt_date(row.get("reporting_date")),
                purpose=_opt_str(row.get("purpose")),
                overlaps_with=_opt_str(row.get("overlaps_with")),
                source_id=_opt_str(row.get("source_id")) or sid,
                evidence_tier=EvidenceTier(str(row.get("evidence_tier", "Documented"))),
            )
            for idx, row in df.iterrows()
        ]
        store.add_money_records(items_m)
        return len(items_m)

    raise ValueError(f"Unsupported record_kind: {record_kind}")
