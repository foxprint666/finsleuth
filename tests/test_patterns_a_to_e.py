"""Tests for Patterns A, B, C, D, and E on known-answer synthetic typologies."""

from fin_investigator.analytics.pattern_a_intermediary import detect_intermediaries
from fin_investigator.analytics.pattern_b_control import detect_common_control
from fin_investigator.analytics.pattern_c_ledger import analyze_stage_aware_ledger
from fin_investigator.analytics.pattern_d_temporal import detect_temporal_coordination
from fin_investigator.analytics.pattern_e_trade import detect_trade_anomalies
from fin_investigator.store.db import ForensicStore
from fin_investigator.synthetic.generator import populate_synthetic_investigation


def _make_demo_store() -> ForensicStore:
    store = ForensicStore(":memory:")
    populate_synthetic_investigation(store, seed=42)
    return store


def test_pattern_a_intermediary_and_whitelist() -> None:
    store = _make_demo_store()
    alerts, metrics = detect_intermediaries(
        store.get_df("entities"),
        store.get_df("relationships"),
        store.get_df("money_records"),
        rewiring_iterations=30,
    )
    flagged_ids = {eid for a in alerts for eid in a.entity_ids}
    assert "ENT_HUB_A" in flagged_ids
    assert "ENT_BANK_01" not in flagged_ids  # Whitelisted expected intermediary
    assert not metrics.empty
    for col in ("bc_financial", "bc_contractual", "bc_content"):
        assert col in metrics.columns
    hub_row = metrics[metrics["entity_id"] == "ENT_HUB_A"].iloc[0]
    assert hub_row["bc_financial"] > 0.0
    store.close()


def test_pattern_a_separate_layer_centrality() -> None:
    from fin_investigator.models.schemas import Entity, EntityType, Relationship, RelationshipType

    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(entity_id="N1", name="Node 1", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="N2", name="Node 2", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="N3", name="Node 3", entity_type=EntityType.ORGANIZATION),
        ]
    )
    store.add_relationships(
        [
            Relationship(
                rel_id="R_FIN_1",
                source_entity_id="N1",
                target_entity_id="N2",
                rel_type=RelationshipType.PAYMENT,
                amount_usd=1000.0,
            ),
            Relationship(
                rel_id="R_FIN_2",
                source_entity_id="N2",
                target_entity_id="N3",
                rel_type=RelationshipType.PAYMENT,
                amount_usd=1000.0,
            ),
            Relationship(
                rel_id="R_CON_1",
                source_entity_id="N1",
                target_entity_id="N3",
                rel_type=RelationshipType.SUBCONTRACT,
            ),
            Relationship(
                rel_id="R_CON_2",
                source_entity_id="N3",
                target_entity_id="N2",
                rel_type=RelationshipType.SUBCONTRACT,
            ),
        ]
    )
    _, metrics = detect_intermediaries(
        store.get_df("entities"),
        store.get_df("relationships"),
        store.get_df("money_records"),
        rewiring_iterations=10,
    )
    by_id = metrics.set_index("entity_id")
    # N2 bridges N1-N3 on the financial layer; N3 bridges N1-N2 on the contractual layer; content layer is empty
    assert by_id.loc["N2", "bc_financial"] > 0.0
    assert by_id.loc["N3", "bc_financial"] == 0.0
    assert by_id.loc["N3", "bc_contractual"] > 0.0
    assert by_id.loc["N2", "bc_content"] == 0.0
    store.close()


def test_pattern_b_common_control_and_cycle() -> None:
    store = _make_demo_store()
    alerts, ubo_df = detect_common_control(
        store.get_df("entities"),
        store.get_df("relationships"),
        store.get_df("money_records"),
    )
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_PATTERN_B_CYCLE" in hyps
    assert "H_PATTERN_B_NOMINEE" in hyps
    assert "H_PATTERN_B_COMMON_CTRL" in hyps
    assert not ubo_df.empty
    store.close()


def test_pattern_c_stage_aware_ledger() -> None:
    store = _make_demo_store()
    alerts, funnel = analyze_stage_aware_ledger(
        store.get_df("entities"),
        store.get_df("money_records"),
    )
    row = funnel[funnel["flow_group"] == "FG_RELIEF_2026"].iloc[0]
    assert row["naive_sum_usd"] == 3_550_000.0
    assert row["upper_bound_usd"] == 800_000.0
    assert row["overstatement_ratio"] > 4.0
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_PATTERN_C_OVERSTATE" in hyps
    assert "H_PATTERN_C_DELIVERY_GAP" in hyps
    store.close()


def test_pattern_d_temporal_coordination() -> None:
    store = _make_demo_store()
    alerts, motifs = detect_temporal_coordination(
        store.get_df("entities"),
        store.get_df("relationships"),
        store.get_df("money_records"),
        permutations=100,
    )
    assert len(motifs) >= 6
    assert len(alerts) >= 1
    assert alerts[0].null_model is not None
    store.close()


def test_pattern_e_trade_anomalies() -> None:
    store = _make_demo_store()
    alerts, findings = detect_trade_anomalies(
        store.get_df("entities"),
        store.get_df("trade_documents"),
    )
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_PATTERN_E_4WAY" in hyps
    assert "H_PATTERN_E_PRICE" in hyps
    assert not findings.empty
    store.close()
