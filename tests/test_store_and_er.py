"""Tests for DuckDB store, CSV ingestion with SHA-256, and probabilistic entity resolution."""

from pathlib import Path

from fin_investigator.models.schemas import Entity, EntityType, ReviewStatus
from fin_investigator.resolution.entity_resolver import resolve_entities
from fin_investigator.store.db import ForensicStore
from fin_investigator.store.ingest import ingest_csv_file


def test_csv_ingest_and_chain_of_custody(tmp_path: Path) -> None:
    csv_file = tmp_path / "entities.csv"
    csv_file.write_text(
        "entity_id,name,entity_type,tax_id,address\n"
        "E1,Acme Logistics LLC,organization,T100,100 Main St\n"
        "E2,Acme Logistics Ltd.,organization,T100,100 Main St\n",
        encoding="utf-8",
    )
    store = ForensicStore(tmp_path / "test.duckdb")
    count = ingest_csv_file(store, csv_file, "entities")
    assert count == 2

    sources = store.get_df("source_documents")
    assert len(sources) == 1
    assert len(sources.iloc[0]["sha256"]) == 64

    audit = store.get_df("audit_log")
    assert "register_source" in audit["action"].values
    store.close()


def test_entity_resolution_idf_address_and_reversible_edges() -> None:
    store = ForensicStore(":memory:")
    # 5 unrelated companies sharing a registered-agent address should NOT match on address alone
    entities = [
        Entity(
            entity_id=f"REG_{i}",
            name=f"Completely Different Firm {i}",
            entity_type=EntityType.ORGANIZATION,
            address="1209 Orange St, Wilmington, DE",
        )
        for i in range(5)
    ]
    # 2 actually matching companies sharing tax_id and similar name
    entities.extend(
        [
            Entity(
                entity_id="M1",
                name="Meridian Supply Co",
                entity_type=EntityType.ORGANIZATION,
                tax_id="TAX-99102",
                address="45 Harbor Rd",
            ),
            Entity(
                entity_id="M2",
                name="Meridian Supply Company Ltd.",
                entity_type=EntityType.ORGANIZATION,
                tax_id="TAX-99102",
                address="45 Harbor Rd",
            ),
        ]
    )
    store.add_entities(entities)
    edges = resolve_entities(store.get_df("entities"))
    assert len(edges) == 1
    assert {edges[0].entity_id_a, edges[0].entity_id_b} == {"M1", "M2"}
    assert edges[0].review_status == ReviewStatus.APPROVED

    store.add_same_as_edges(edges)
    store.update_same_as_status(edges[0].edge_id, ReviewStatus.REJECTED, reviewer="tester")
    df_same = store.get_df("same_as_edges")
    assert df_same.iloc[0]["review_status"] == "rejected"
    store.update_same_as_status(edges[0].edge_id, ReviewStatus.APPROVED, reviewer="tester")
    df_same = store.get_df("same_as_edges")
    assert df_same.iloc[0]["review_status"] == "approved"
    store.close()
