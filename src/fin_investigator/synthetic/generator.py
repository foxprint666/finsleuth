"""Known-answer synthetic investigation dataset with injected Patterns A-E and Domains F-S."""

from __future__ import annotations

import hashlib
import random
from datetime import date, datetime, timedelta, timezone

from fin_investigator.models.schemas import (
    CrossModalClaim,
    CryptoTransaction,
    Entity,
    EntityType,
    EvidenceTier,
    ExpenseClaim,
    FinancialStatement,
    LedgerEntry,
    MarketTickOrSeries,
    MediaMention,
    MoneyRecord,
    MoneyStatus,
    PayrollRecord,
    ProcurementTender,
    Relationship,
    RelationshipType,
    SourceDocument,
    TaxInvoice,
    TradeDocument,
)
from fin_investigator.store.db import ForensicStore


def _fake_sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def populate_synthetic_investigation(store: ForensicStore, seed: int = 42) -> dict[str, int]:
    """Populate store with clean baseline + injected red-team forensic typologies."""
    rng = random.Random(seed)
    store.clear_all()

    sources = [
        SourceDocument(
            source_id="SRC_REG_01",
            title="Corporate & Beneficial Ownership Registry",
            source_type="registry",
            sha256=_fake_sha("SRC_REG_01"),
            reporting_lag_days=2,
        ),
        SourceDocument(
            source_id="SRC_BANK_01",
            title="Bank & Wire Disbursement Ledger",
            source_type="bank_record",
            sha256=_fake_sha("SRC_BANK_01"),
            reporting_lag_days=0,
        ),
        SourceDocument(
            source_id="SRC_PROC_01",
            title="Public Procurement & OCDS Portal",
            source_type="procurement",
            sha256=_fake_sha("SRC_PROC_01"),
            reporting_lag_days=5,
        ),
        SourceDocument(
            source_id="SRC_TRADE_01",
            title="Customs & Bill of Lading Extracts",
            source_type="trade",
            sha256=_fake_sha("SRC_TRADE_01"),
            reporting_lag_days=3,
        ),
        SourceDocument(
            source_id="SRC_MEDIA_01",
            title="FARA / Campaign Delivery Disclosures",
            source_type="filing",
            sha256=_fake_sha("SRC_MEDIA_01"),
            reporting_lag_days=14,
        ),
    ]
    store.add_source_documents(sources)

    entities: list[Entity] = [
        # Whitelisted legitimate bank
        Entity(
            entity_id="ENT_BANK_01",
            name="Global Clearing Bank AG",
            entity_type=EntityType.BANK_ACCOUNT,
            jurisdiction="DE",
            expected_intermediary=True,
            source_id="SRC_REG_01",
        ),
        # Pattern A: Intermediary hub + upstream donors + downstream channels
        Entity(
            entity_id="ENT_DONOR_1",
            name="Civic Policy Ministry",
            entity_type=EntityType.GOVERNMENT,
            jurisdiction="IL",
            source_id="SRC_MEDIA_01",
        ),
        Entity(
            entity_id="ENT_DONOR_2",
            name="Atlantic Strategic Foundation",
            entity_type=EntityType.NGO,
            jurisdiction="US",
            source_id="SRC_MEDIA_01",
        ),
        Entity(
            entity_id="ENT_HUB_A",
            name="Relay Bridge Solutions LLC",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="US-DE",
            registration_number="DE-882104",
            address="1209 Orange St, Wilmington, DE",
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_CHAN_1",
            name="Northstar Digital Media",
            entity_type=EntityType.MEDIA_CHANNEL,
            jurisdiction="US",
            source_id="SRC_MEDIA_01",
        ),
        Entity(
            entity_id="ENT_CHAN_2",
            name="Beacon Analytics Group",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="US",
            source_id="SRC_MEDIA_01",
        ),
        Entity(
            entity_id="ENT_CHAN_3",
            name="Pulse Video Network",
            entity_type=EntityType.MEDIA_CHANNEL,
            jurisdiction="US",
            source_id="SRC_MEDIA_01",
        ),
        Entity(
            entity_id="ENT_CHAN_4",
            name="Vanguard Polling Partners",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="US",
            source_id="SRC_MEDIA_01",
        ),
        # Pattern B: Common control + circular ring + ER duplicate
        Entity(
            entity_id="ENT_PERSON_UBO",
            name="Alistair Vance",
            entity_type=EntityType.PERSON,
            jurisdiction="UK",
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_CTRL_1",
            name="Apex Logistics Ltd",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="UK",
            registration_number="UK-44019",
            tax_id="TAX-44019",
            address="1209 Orange St, Wilmington, DE",
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_CTRL_2",
            name="Meridian Supply Co",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="CY",
            tax_id="TAX-99102",
            address="45 Harbor Rd, Limassol",
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_CTRL_2_DUP",
            name="Meridian Supply Company Ltd.",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="CY",
            tax_id="TAX-99102",
            address="45 Harbor Rd, Limassol",
            source_id="SRC_PROC_01",
        ),
        Entity(
            entity_id="ENT_RING_1",
            name="Helios Capital Holdings",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="BVI",
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_RING_2",
            name="Selene Ventures Ltd",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="PA",
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_RING_3",
            name="Orion Trust Corp",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="KY",
            source_id="SRC_REG_01",
        ),
        # Clean baseline entities
        Entity(
            entity_id="ENT_BUYER_CLEAN",
            name="Metro Relief Authority",
            entity_type=EntityType.NGO,
            jurisdiction="CH",
            source_id="SRC_PROC_01",
        ),
        Entity(
            entity_id="ENT_SUPP_CLEAN_1",
            name="Alpine Medical Supplies",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="CH",
            source_id="SRC_PROC_01",
        ),
        Entity(
            entity_id="ENT_SUPP_CLEAN_2",
            name="Nordic Freight & Goods",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="SE",
            source_id="SRC_PROC_01",
        ),
        # Domains H, L, M: Employees & Dormant 0-employee Shell Vendor
        Entity(
            entity_id="ENT_EMP_INSIDER",
            name="Marcus Vance-Hale",
            entity_type=EntityType.EMPLOYEE,
            jurisdiction="US",
            phone="+1-555-0199",
            bank_account="ACCT-SHELL-9901",
            valid_from=date(2025, 1, 1),
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_EMP_GHOST",
            name="Ghost Worker X",
            entity_type=EntityType.EMPLOYEE,
            jurisdiction="US",
            bank_account="ACCT-SHELL-9901",
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_EMP_PEER_1",
            name="Elena Rostova",
            entity_type=EntityType.EMPLOYEE,
            jurisdiction="US",
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_EMP_PEER_2",
            name="David Chen",
            entity_type=EntityType.EMPLOYEE,
            jurisdiction="US",
            source_id="SRC_REG_01",
        ),
        Entity(
            entity_id="ENT_SHELL_VENDOR",
            name="Mirage Consulting SPV Ltd",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="BVI",
            phone="+1-555-0199",
            bank_account="ACCT-SHELL-9901",
            incorporation_date=date(2026, 1, 10),
            is_dormant=True,
            employee_count=0,
            source_id="SRC_REG_01",
        ),
        # Domain O: Crypto wallets
        Entity(
            entity_id="ENT_WALLET_1",
            name="bc1q_suspect_alpha",
            entity_type=EntityType.CRYPTO_WALLET,
            source_id="SRC_BANK_01",
        ),
        Entity(
            entity_id="ENT_WALLET_2",
            name="bc1q_mixer_exit",
            entity_type=EntityType.CRYPTO_WALLET,
            source_id="SRC_BANK_01",
        ),
        # Domain Q: Dedicated NGO grant donor & recipient
        Entity(
            entity_id="ENT_NGO_DONOR",
            name="Global Aid Endowment",
            entity_type=EntityType.NGO,
            jurisdiction="CH",
            source_id="SRC_MEDIA_01",
        ),
        Entity(
            entity_id="ENT_NGO_HEALTH",
            name="Sahel Health Initiative",
            entity_type=EntityType.NGO,
            jurisdiction="KE",
            source_id="SRC_MEDIA_01",
        ),
    ]
    store.add_entities(entities)

    rels: list[Relationship] = [
        # Pattern A upstream & downstream (distinct sources)
        Relationship(
            rel_id="REL_A1",
            source_entity_id="ENT_DONOR_1",
            target_entity_id="ENT_HUB_A",
            rel_type=RelationshipType.CLIENT_AGENCY,
            event_date=date(2026, 1, 10),
            source_id="SRC_MEDIA_01",
            evidence_tier=EvidenceTier.DOCUMENTED,
        ),
        Relationship(
            rel_id="REL_A2",
            source_entity_id="ENT_DONOR_2",
            target_entity_id="ENT_HUB_A",
            rel_type=RelationshipType.CONTRACT,
            amount_usd=250_000,
            event_date=date(2026, 1, 15),
            source_id="SRC_PROC_01",
            evidence_tier=EvidenceTier.DOCUMENTED,
        ),
        Relationship(
            rel_id="REL_A3",
            source_entity_id="ENT_HUB_A",
            target_entity_id="ENT_CHAN_1",
            rel_type=RelationshipType.PUBLISHING,
            event_date=date(2026, 2, 1),
            source_id="SRC_MEDIA_01",
        ),
        Relationship(
            rel_id="REL_A4",
            source_entity_id="ENT_HUB_A",
            target_entity_id="ENT_CHAN_2",
            rel_type=RelationshipType.PAYMENT,
            amount_usd=180_000,
            event_date=date(2026, 2, 5),
            source_id="SRC_BANK_01",
        ),
        Relationship(
            rel_id="REL_A5",
            source_entity_id="ENT_HUB_A",
            target_entity_id="ENT_CHAN_3",
            rel_type=RelationshipType.PUBLISHING,
            event_date=date(2026, 2, 8),
            source_id="SRC_MEDIA_01",
        ),
        Relationship(
            rel_id="REL_A6",
            source_entity_id="ENT_HUB_A",
            target_entity_id="ENT_CHAN_4",
            rel_type=RelationshipType.PAYMENT,
            amount_usd=150_000,
            event_date=date(2026, 2, 12),
            source_id="SRC_BANK_01",
        ),
        # Legitimate bank edges (should NOT be flagged due to whitelist)
        Relationship(
            rel_id="REL_BANK_1",
            source_entity_id="ENT_BUYER_CLEAN",
            target_entity_id="ENT_BANK_01",
            rel_type=RelationshipType.PAYMENT,
            source_id="SRC_BANK_01",
        ),
        Relationship(
            rel_id="REL_BANK_2",
            source_entity_id="ENT_BANK_01",
            target_entity_id="ENT_SUPP_CLEAN_1",
            rel_type=RelationshipType.PAYMENT,
            source_id="SRC_BANK_01",
        ),
        Relationship(
            rel_id="REL_BANK_3",
            source_entity_id="ENT_BANK_01",
            target_entity_id="ENT_SUPP_CLEAN_2",
            rel_type=RelationshipType.PAYMENT,
            source_id="SRC_BANK_01",
        ),
        # Pattern B: Common control by Alistair Vance over Apex Logistics & Meridian Supply
        Relationship(
            rel_id="REL_B1",
            source_entity_id="ENT_PERSON_UBO",
            target_entity_id="ENT_CTRL_1",
            rel_type=RelationshipType.OWNERSHIP,
            ownership_pct=60.0,
            valid_from=date(2024, 1, 1),
            valid_to=date(2027, 1, 1),
            source_id="SRC_REG_01",
        ),
        Relationship(
            rel_id="REL_B2",
            source_entity_id="ENT_PERSON_UBO",
            target_entity_id="ENT_CTRL_2",
            rel_type=RelationshipType.OWNERSHIP,
            ownership_pct=50.0,
            valid_from=date(2024, 6, 1),
            valid_to=date(2027, 1, 1),
            source_id="SRC_REG_01",
        ),
        # Nominee director appointments (4 directorships)
        Relationship(
            rel_id="REL_B_NOM1",
            source_entity_id="ENT_PERSON_UBO",
            target_entity_id="ENT_RING_1",
            rel_type=RelationshipType.DIRECTORSHIP,
            source_id="SRC_REG_01",
        ),
        Relationship(
            rel_id="REL_B_NOM2",
            source_entity_id="ENT_PERSON_UBO",
            target_entity_id="ENT_RING_2",
            rel_type=RelationshipType.DIRECTORSHIP,
            source_id="SRC_REG_01",
        ),
        Relationship(
            rel_id="REL_B_NOM3",
            source_entity_id="ENT_PERSON_UBO",
            target_entity_id="ENT_RING_3",
            rel_type=RelationshipType.DIRECTORSHIP,
            source_id="SRC_REG_01",
        ),
        Relationship(
            rel_id="REL_B_NOM4",
            source_entity_id="ENT_PERSON_UBO",
            target_entity_id="ENT_HUB_A",
            rel_type=RelationshipType.DIRECTORSHIP,
            source_id="SRC_REG_01",
        ),
        # Circular ownership ring
        Relationship(
            rel_id="REL_RING_1",
            source_entity_id="ENT_RING_1",
            target_entity_id="ENT_RING_2",
            rel_type=RelationshipType.OWNERSHIP,
            ownership_pct=100.0,
            source_id="SRC_REG_01",
        ),
        Relationship(
            rel_id="REL_RING_2",
            source_entity_id="ENT_RING_2",
            target_entity_id="ENT_RING_3",
            rel_type=RelationshipType.OWNERSHIP,
            ownership_pct=100.0,
            source_id="SRC_REG_01",
        ),
        Relationship(
            rel_id="REL_RING_3",
            source_entity_id="ENT_RING_3",
            target_entity_id="ENT_RING_1",
            rel_type=RelationshipType.OWNERSHIP,
            ownership_pct=100.0,
            source_id="SRC_REG_01",
        ),
    ]

    # Pattern D: 6 tightly coordinated donation -> contract/payment motifs (non-periodic spacing)
    base_d = date(2025, 3, 1)
    anchor_offsets = [0, 37, 89, 142, 211, 285]
    for k, off in enumerate(anchor_offsets):
        d_anchor = base_d + timedelta(days=off)
        d_follow = d_anchor + timedelta(days=4 + (k % 4))
        rels.append(
            Relationship(
                rel_id=f"REL_D_ANC_{k}",
                source_entity_id="ENT_DONOR_2",
                target_entity_id="ENT_DONOR_1",
                rel_type=RelationshipType.DONATION,
                amount_usd=25_000,
                event_date=d_anchor,
                knowable_date=d_anchor,
                source_id="SRC_MEDIA_01",
            )
        )
        rels.append(
            Relationship(
                rel_id=f"REL_D_FOL_{k}",
                source_entity_id="ENT_DONOR_1",
                target_entity_id="ENT_HUB_A",
                rel_type=RelationshipType.CONTRACT,
                amount_usd=120_000,
                event_date=d_follow,
                knowable_date=d_follow,
                source_id="SRC_PROC_01",
            )
        )

    store.add_relationships(rels)

    # Money records: Pattern A pass-through + Pattern B common-control tx + Pattern C stage funnel
    money_records: list[MoneyRecord] = [
        # Pattern A pass-through ($500k in, $460k out -> 0.92 pass-through)
        MoneyRecord(
            record_id="MR_A_IN1",
            flow_group_id="FG_HUB_A_IN",
            source_entity_id="ENT_DONOR_1",
            target_entity_id="ENT_HUB_A",
            status=MoneyStatus.PAID,
            amount=300_000,
            amount_usd=300_000,
            event_date=date(2026, 1, 20),
            source_id="SRC_BANK_01",
        ),
        MoneyRecord(
            record_id="MR_A_IN2",
            flow_group_id="FG_HUB_A_IN",
            source_entity_id="ENT_DONOR_2",
            target_entity_id="ENT_HUB_A",
            status=MoneyStatus.PAID,
            amount=200_000,
            amount_usd=200_000,
            event_date=date(2026, 1, 22),
            source_id="SRC_MEDIA_01",
        ),
        MoneyRecord(
            record_id="MR_A_OUT1",
            flow_group_id="FG_HUB_A_OUT1",
            source_entity_id="ENT_HUB_A",
            target_entity_id="ENT_CHAN_2",
            status=MoneyStatus.PAID,
            amount=260_000,
            amount_usd=260_000,
            event_date=date(2026, 2, 5),
            source_id="SRC_BANK_01",
        ),
        MoneyRecord(
            record_id="MR_A_OUT2",
            flow_group_id="FG_HUB_A_OUT2",
            source_entity_id="ENT_HUB_A",
            target_entity_id="ENT_CHAN_4",
            status=MoneyStatus.PAID,
            amount=200_000,
            amount_usd=200_000,
            event_date=date(2026, 2, 12),
            source_id="SRC_BANK_01",
        ),
        # Pattern B common-control transaction during overlap
        MoneyRecord(
            record_id="MR_B_CTRL",
            flow_group_id="FG_COMMON_CTRL",
            source_entity_id="ENT_CTRL_1",
            target_entity_id="ENT_CTRL_2",
            status=MoneyStatus.PAID,
            amount=340_000,
            amount_usd=340_000,
            event_date=date(2025, 9, 15),
            source_id="SRC_BANK_01",
        ),
        # Pattern C: Stage-summation overstatement + unverified delivery
        MoneyRecord(
            record_id="MR_C_1",
            flow_group_id="FG_RELIEF_2026",
            source_entity_id="ENT_BUYER_CLEAN",
            target_entity_id="ENT_CTRL_1",
            status=MoneyStatus.PLEDGED,
            amount=1_000_000,
            amount_usd=1_000_000,
            event_date=date(2026, 1, 5),
            source_id="SRC_PROC_01",
        ),
        MoneyRecord(
            record_id="MR_C_2",
            flow_group_id="FG_RELIEF_2026",
            source_entity_id="ENT_BUYER_CLEAN",
            target_entity_id="ENT_CTRL_1",
            status=MoneyStatus.CONTRACTED_CEILING,
            amount=1_000_000,
            amount_usd=1_000_000,
            event_date=date(2026, 1, 15),
            source_id="SRC_PROC_01",
        ),
        MoneyRecord(
            record_id="MR_C_3",
            flow_group_id="FG_RELIEF_2026",
            source_entity_id="ENT_BUYER_CLEAN",
            target_entity_id="ENT_CTRL_1",
            status=MoneyStatus.INVOICED,
            amount=800_000,
            amount_usd=800_000,
            event_date=date(2026, 2, 1),
            source_id="SRC_PROC_01",
        ),
        MoneyRecord(
            record_id="MR_C_4",
            flow_group_id="FG_RELIEF_2026",
            source_entity_id="ENT_BUYER_CLEAN",
            target_entity_id="ENT_CTRL_1",
            status=MoneyStatus.PAID,
            amount=750_000,
            amount_usd=750_000,
            event_date=date(2026, 2, 10),
            source_id="SRC_BANK_01",
        ),
        # Clean delivered flow
        MoneyRecord(
            record_id="MR_CLEAN_1",
            flow_group_id="FG_CLEAN_MED",
            source_entity_id="ENT_BUYER_CLEAN",
            target_entity_id="ENT_SUPP_CLEAN_1",
            status=MoneyStatus.PAID,
            amount=120_000,
            amount_usd=120_000,
            event_date=date(2026, 2, 15),
            source_id="SRC_BANK_01",
        ),
        MoneyRecord(
            record_id="MR_CLEAN_2",
            flow_group_id="FG_CLEAN_MED",
            source_entity_id="ENT_BUYER_CLEAN",
            target_entity_id="ENT_SUPP_CLEAN_1",
            status=MoneyStatus.DELIVERED_VERIFIED,
            amount=120_000,
            amount_usd=120_000,
            event_date=date(2026, 2, 28),
            source_id="SRC_TRADE_01",
        ),
        # Domain J: Smurfing / structuring just below $10k (4 x $9,600-$9,850)
        *[
            MoneyRecord(
                record_id=f"MR_J_SMURF_{i}",
                flow_group_id="FG_J_SMURF",
                source_entity_id="ENT_CTRL_1",
                target_entity_id="ENT_RING_1",
                status=MoneyStatus.PAID,
                amount=9_600.0 + i * 75.0,
                amount_usd=9_600.0 + i * 75.0,
                event_date=date(2026, 3, 1 + i),
                source_id="SRC_BANK_01",
            )
            for i in range(4)
        ],
        # Domain J: Round-trip money cycle (ENT_RING_1 -> ENT_RING_2 -> ENT_RING_3 -> ENT_RING_1)
        MoneyRecord(
            record_id="MR_J_CYC_1",
            flow_group_id="FG_J_CYCLE",
            source_entity_id="ENT_RING_1",
            target_entity_id="ENT_RING_2",
            status=MoneyStatus.PAID,
            amount=150_000,
            amount_usd=150_000,
            event_date=date(2026, 3, 10),
            source_id="SRC_BANK_01",
        ),
        MoneyRecord(
            record_id="MR_J_CYC_2",
            flow_group_id="FG_J_CYCLE",
            source_entity_id="ENT_RING_2",
            target_entity_id="ENT_RING_3",
            status=MoneyStatus.PAID,
            amount=148_000,
            amount_usd=148_000,
            event_date=date(2026, 3, 11),
            source_id="SRC_BANK_01",
        ),
        MoneyRecord(
            record_id="MR_J_CYC_3",
            flow_group_id="FG_J_CYCLE",
            source_entity_id="ENT_RING_3",
            target_entity_id="ENT_RING_1",
            status=MoneyStatus.PAID,
            amount=146_000,
            amount_usd=146_000,
            event_date=date(2026, 3, 12),
            source_id="SRC_BANK_01",
        ),
        # Domain M: High inflow ($420k) to dormant 0-employee shell ENT_SHELL_VENDOR
        MoneyRecord(
            record_id="MR_M_SHELL_1",
            flow_group_id="FG_M_SHELL",
            source_entity_id="ENT_DONOR_1",
            target_entity_id="ENT_SHELL_VENDOR",
            status=MoneyStatus.PAID,
            amount=420_000,
            amount_usd=420_000,
            event_date=date(2026, 3, 15),
            source_id="SRC_BANK_01",
        ),
        # Domain Q: NGO/IATI grant traceability, >180d lag, stalled commitment, overhead & circularity
        MoneyRecord(
            record_id="MR_Q_COMM_1",
            flow_group_id="FG_NGO_GRANT_1",
            source_entity_id="ENT_NGO_DONOR",
            target_entity_id="ENT_NGO_HEALTH",
            status=MoneyStatus.COMMITTED,
            amount=300_000,
            amount_usd=300_000,
            event_date=date(2026, 1, 5),
            purpose="grant_commitment",
            source_id="SRC_MEDIA_01",
        ),
        MoneyRecord(
            record_id="MR_Q_DISB_1",
            flow_group_id="FG_NGO_GRANT_1",
            source_entity_id="ENT_NGO_DONOR",
            target_entity_id="ENT_NGO_HEALTH",
            status=MoneyStatus.PAID,
            amount=280_000,
            amount_usd=280_000,
            event_date=date(2026, 1, 15),
            purpose="grant_disbursement",
            source_id="SRC_BANK_01",
        ),
        MoneyRecord(
            record_id="MR_Q_EXP_1",
            flow_group_id="FG_NGO_GRANT_1",
            source_entity_id="ENT_NGO_HEALTH",
            target_entity_id="ENT_SUPP_CLEAN_1",
            status=MoneyStatus.DELIVERED_VERIFIED,
            amount=200_000,
            amount_usd=200_000,
            event_date=date(2026, 8, 20),
            purpose="program_expenditure",
            source_id="SRC_MEDIA_01",
        ),
        MoneyRecord(
            record_id="MR_Q_STALL_1",
            flow_group_id="FG_NGO_STALLED",
            source_entity_id="ENT_NGO_DONOR",
            target_entity_id="ENT_NGO_HEALTH",
            status=MoneyStatus.COMMITTED,
            amount=150_000,
            amount_usd=150_000,
            event_date=date(2026, 2, 1),
            purpose="grant_commitment",
            source_id="SRC_MEDIA_01",
        ),
        MoneyRecord(
            record_id="MR_Q_ADMIN_1",
            flow_group_id="FG_NGO_OVERHEAD",
            source_entity_id="ENT_NGO_HEALTH",
            target_entity_id="ENT_RING_1",
            status=MoneyStatus.PAID,
            amount=160_000,
            amount_usd=160_000,
            event_date=date(2026, 3, 20),
            purpose="admin_overhead",
            source_id="SRC_BANK_01",
        ),
        MoneyRecord(
            record_id="MR_Q_CYC_1",
            flow_group_id="FG_NGO_CYCLE",
            source_entity_id="ENT_NGO_HEALTH",
            target_entity_id="ENT_RING_2",
            status=MoneyStatus.PAID,
            amount=50_000,
            amount_usd=50_000,
            event_date=date(2026, 3, 22),
            purpose="subgrant_transfer",
            source_id="SRC_BANK_01",
        ),
        MoneyRecord(
            record_id="MR_Q_CYC_2",
            flow_group_id="FG_NGO_CYCLE",
            source_entity_id="ENT_RING_2",
            target_entity_id="ENT_NGO_HEALTH",
            status=MoneyStatus.PAID,
            amount=48_000,
            amount_usd=48_000,
            event_date=date(2026, 3, 24),
            purpose="subgrant_return",
            source_id="SRC_BANK_01",
        ),
    ]
    store.add_money_records(money_records)

    # Pattern E: Trade documents (4 normal + 1 phantom/over-invoiced order)
    trade_docs: list[TradeDocument] = []
    for idx in range(5):
        oid = f"ORD_MED_{idx+1}"
        up = 450.0 + idx * 12.0
        for dt_type in ("po", "invoice", "bill_of_lading", "goods_receipt"):
            trade_docs.append(
                TradeDocument(
                    doc_id=f"TD_{oid}_{dt_type}",
                    order_id=oid,
                    doc_type=dt_type,
                    buyer_entity_id="ENT_BUYER_CLEAN",
                    supplier_entity_id="ENT_SUPP_CLEAN_1",
                    commodity_code="HS-8504",
                    description="Power transformer units",
                    quantity=100.0,
                    unit_price_usd=up,
                    total_value_usd=100.0 * up,
                    origin_port="Hamburg",
                    destination_port="Mombasa",
                    doc_date=date(2026, 1, 10 + idx),
                    source_id="SRC_TRADE_01",
                )
            )
    # Injected Pattern E anomaly: phantom shipment + 10x over-invoicing
    trade_docs.append(
        TradeDocument(
            doc_id="TD_ORD_ANOM_PO",
            order_id="ORD_ANOM_99",
            doc_type="po",
            buyer_entity_id="ENT_BUYER_CLEAN",
            supplier_entity_id="ENT_CTRL_2",
            commodity_code="HS-8504",
            description="Power transformer units",
            quantity=100.0,
            unit_price_usd=450.0,
            total_value_usd=45_000.0,
            origin_port="Limassol",
            destination_port="Mombasa",
            doc_date=date(2026, 2, 1),
            source_id="SRC_TRADE_01",
        )
    )
    trade_docs.append(
        TradeDocument(
            doc_id="TD_ORD_ANOM_INV",
            order_id="ORD_ANOM_99",
            doc_type="invoice",
            buyer_entity_id="ENT_BUYER_CLEAN",
            supplier_entity_id="ENT_CTRL_2",
            commodity_code="HS-8504",
            description="Power transformer units",
            quantity=40.0,
            unit_price_usd=4_500.0,
            total_value_usd=180_000.0,
            origin_port="Limassol",
            destination_port="Mombasa",
            doc_date=date(2026, 2, 3),
            source_id="SRC_TRADE_01",
            pdf_metadata_hash="pdf_fp_cloned_9988",
        )
    )
    # Domain P: Reused pdf_metadata_hash across distinct supplier/order, date inversion, and arithmetic mismatch
    trade_docs.append(
        TradeDocument(
            doc_id="TD_ORD_CLONE_PO",
            order_id="ORD_CLONE_100",
            doc_type="po",
            buyer_entity_id="ENT_BUYER_CLEAN",
            supplier_entity_id="ENT_RING_1",
            commodity_code="HS-8504",
            description="Power transformer units",
            quantity=50.0,
            unit_price_usd=460.0,
            total_value_usd=23_000.0,
            origin_port="Limassol",
            destination_port="Mombasa",
            doc_date=date(2026, 2, 10),
            source_id="SRC_TRADE_01",
        )
    )
    trade_docs.append(
        TradeDocument(
            doc_id="TD_ORD_CLONE_INV",
            order_id="ORD_CLONE_100",
            doc_type="invoice",
            buyer_entity_id="ENT_BUYER_CLEAN",
            supplier_entity_id="ENT_RING_1",
            commodity_code="HS-8504",
            description="Power transformer units",
            quantity=50.0,
            unit_price_usd=460.0,
            total_value_usd=39_500.0,  # arithmetic mismatch (50*460=23000 != 39500)
            origin_port="Limassol",
            destination_port="Mombasa",
            doc_date=date(2026, 2, 1),  # date inversion (before PO 2026-02-10)
            source_id="SRC_TRADE_01",
            pdf_metadata_hash="pdf_fp_cloned_9988",
        )
    )
    store.add_trade_documents(trade_docs)

    # Domain K: Procurement tenders (3 competitive + 1 high-CRI single-bidder overrun)
    tenders = [
        ProcurementTender(
            tender_id=f"TND_CLEAN_{i}",
            buyer_entity_id="ENT_BUYER_CLEAN",
            winner_entity_id="ENT_SUPP_CLEAN_1",
            sector="medical",
            procedure_type="open",
            num_bidders=5,
            advertisement_days=28,
            initial_value_usd=100_000,
            final_value_usd=102_000,
            award_date=date(2026, 1, 5 + i),
            source_id="SRC_PROC_01",
        )
        for i in range(3)
    ]
    tenders.append(
        ProcurementTender(
            tender_id="TND_RISK_77",
            buyer_entity_id="ENT_DONOR_1",
            winner_entity_id="ENT_CTRL_1",
            sector="logistics",
            procedure_type="direct",
            num_bidders=1,
            advertisement_days=3,
            initial_value_usd=500_000,
            final_value_usd=750_000,
            award_date=date(2026, 2, 1),
            source_id="SRC_PROC_01",
        )
    )
    tenders.append(
        ProcurementTender(
            tender_id="TND_SHELL_88",
            buyer_entity_id="ENT_DONOR_1",
            winner_entity_id="ENT_SHELL_VENDOR",
            sector="advisory",
            procedure_type="open",
            num_bidders=2,
            advertisement_days=14,
            initial_value_usd=400_000,
            final_value_usd=420_000,
            award_date=date(2026, 3, 1),
            source_id="SRC_PROC_01",
        )
    )
    # Domain K: Cover-bidding price screen + win rotation + co-bidding cluster
    for r_idx in range(4):
        rot_winner = "ENT_CTRL_1" if r_idx % 2 == 0 else "ENT_CTRL_2"
        tenders.append(
            ProcurementTender(
                tender_id=f"TND_ROT_{r_idx + 1}",
                buyer_entity_id="ENT_DONOR_2",
                winner_entity_id=rot_winner,
                sector="infrastructure",
                procedure_type="open",
                num_bidders=3,
                advertisement_days=21,
                initial_value_usd=200_000,
                final_value_usd=205_000,
                award_date=date(2026, 1, 10) + timedelta(days=r_idx * 15),
                bidder_prices_usd=[200_000.0, 201_000.0, 202_000.0] if r_idx == 0 else [200_000.0, 240_000.0, 260_000.0],
                bidder_entity_ids=["ENT_CTRL_1", "ENT_CTRL_2", "ENT_RING_1"],
                source_id="SRC_PROC_01",
            )
        )
    store.add_procurement_tenders(tenders)

    # Domains F, G, S: Ledger entries (Benford violation + AP duplicates + threshold bunching + SoD)
    ledger_entries: list[LedgerEntry] = []
    for i in range(60):
        # Heavy bias toward leading digits 8 and 9 to trigger Benford nonconformity
        lead = rng.choice([8, 9, 8, 9, 7, 1, 2])
        amt = float(lead * 1000 + rng.randint(10, 999))
        ledger_entries.append(
            LedgerEntry(
                entry_id=f"LE_SYN_{i:03d}",
                entity_id="ENT_CTRL_1",
                account_code="5100-CONSULTING",
                counterparty_id="ENT_CTRL_2",
                amount_usd=amt,
                posting_date=date(2026, 1, 1) + timedelta(days=i % 45),
                preparer_id="USR_FIN_01",
                approver_id="USR_FIN_01" if i < 2 else "USR_MGR_02",
                approval_limit_usd=10_000.0,
                source_id="SRC_BANK_01",
            )
        )
    # Threshold-avoidance bunching just below $10,000
    for j in range(5):
        ledger_entries.append(
            LedgerEntry(
                entry_id=f"LE_BUNCH_{j}",
                entity_id="ENT_CTRL_1",
                account_code="5200-LOGISTICS",
                counterparty_id="ENT_SUPP_CLEAN_2",
                amount_usd=9_850.0 + j * 25.0,
                posting_date=date(2026, 2, 10 + j),
                preparer_id="USR_FIN_02",
                approver_id="USR_MGR_02",
                approval_limit_usd=10_000.0,
                source_id="SRC_BANK_01",
            )
        )
    # Fuzzy duplicate invoices
    ledger_entries.append(
        LedgerEntry(
            entry_id="LE_DUP_1",
            entity_id="ENT_BUYER_CLEAN",
            account_code="5300-FREIGHT",
            counterparty_id="ENT_CTRL_2",
            amount_usd=24_500.0,
            posting_date=date(2026, 2, 14),
            preparer_id="USR_FIN_02",
            approver_id="USR_MGR_02",
            invoice_number="INV-2026-0881",
            source_id="SRC_BANK_01",
        )
    )
    ledger_entries.append(
        LedgerEntry(
            entry_id="LE_DUP_2",
            entity_id="ENT_BUYER_CLEAN",
            account_code="5300-FREIGHT",
            counterparty_id="ENT_CTRL_2",
            amount_usd=24_500.0,
            posting_date=date(2026, 2, 18),
            preparer_id="USR_FIN_02",
            approver_id="USR_MGR_02",
            invoice_number="INV-2026-0881A",
            source_id="SRC_BANK_01",
        )
    )
    # Domain G: Invoice sequence gap (INV-SEQ-001, 002, 005 -> missing 003..004)
    for seq_num in (1, 2, 5):
        ledger_entries.append(
            LedgerEntry(
                entry_id=f"LE_SEQ_{seq_num:03d}",
                entity_id="ENT_BUYER_CLEAN",
                account_code="5400-MEDICAL",
                counterparty_id="ENT_SUPP_CLEAN_1",
                amount_usd=4_200.0 + seq_num * 110.0,
                posting_date=date(2026, 3, 10 + seq_num),
                preparer_id="USR_FIN_02",
                approver_id="USR_MGR_02",
                invoice_number=f"INV-SEQ-{seq_num:03d}",
                source_id="SRC_BANK_01",
            )
        )
    # Domain F: Quarter-end / rogue preparer / rare (account_code, counterparty_id) pair
    for q_idx, q_day in enumerate((29, 30, 31)):
        ledger_entries.append(
            LedgerEntry(
                entry_id=f"LE_QEND_{q_idx}",
                entity_id="ENT_CTRL_1",
                account_code="5999-ADVISORY" if q_idx == 2 else "5100-CONSULTING",
                counterparty_id="ENT_RING_3" if q_idx == 2 else "ENT_CTRL_2",
                amount_usd=25_000.0 + q_idx * 5_000.0,
                posting_date=date(2026, 3, q_day),
                preparer_id="USR_ROGUE_09",
                approver_id="USR_MGR_02",
                source_id="SRC_BANK_01",
            )
        )
    store.add_ledger_entries(ledger_entries)

    # Domain H: Payroll & Expense Claims (ghost employee, shared bank, zero-attendance, peer outlier, duplicate pHash)
    payroll_records = [
        PayrollRecord(
            record_id="PR_GHOST_1",
            employee_entity_id="ENT_EMP_GHOST",
            employer_entity_id="ENT_DONOR_1",
            role="analyst",
            department="operations",
            pay_period="2026-02",
            pay_date=date(2026, 2, 28),
            gross_pay_usd=6_500.0,
            bank_account="ACCT-SHELL-9901",
            hr_status="terminated",
            leave_days_taken=0,
            attendance_days=0,
            source_id="SRC_BANK_01",
        ),
        PayrollRecord(
            record_id="PR_INSIDER_1",
            employee_entity_id="ENT_EMP_INSIDER",
            employer_entity_id="ENT_DONOR_1",
            role="analyst",
            department="procurement",
            pay_period="2026-02",
            pay_date=date(2026, 2, 28),
            gross_pay_usd=7_200.0,
            bank_account="ACCT-SHELL-9901",
            hr_status="active",
            leave_days_taken=2,
            attendance_days=18,
            source_id="SRC_BANK_01",
        ),
        PayrollRecord(
            record_id="PR_PEER_1",
            employee_entity_id="ENT_EMP_PEER_1",
            employer_entity_id="ENT_DONOR_1",
            role="analyst",
            department="operations",
            pay_period="2026-02",
            pay_date=date(2026, 2, 28),
            gross_pay_usd=6_800.0,
            bank_account="ACCT-CLEAN-1001",
            hr_status="active",
            leave_days_taken=1,
            attendance_days=19,
            source_id="SRC_BANK_01",
        ),
        PayrollRecord(
            record_id="PR_PEER_2",
            employee_entity_id="ENT_EMP_PEER_2",
            employer_entity_id="ENT_DONOR_1",
            role="analyst",
            department="operations",
            pay_period="2026-02",
            pay_date=date(2026, 2, 28),
            gross_pay_usd=6_900.0,
            bank_account="ACCT-CLEAN-1002",
            hr_status="active",
            leave_days_taken=2,
            attendance_days=18,
            source_id="SRC_BANK_01",
        ),
    ]
    store.add_payroll_records(payroll_records)

    expense_claims = [
        ExpenseClaim(
            claim_id="EXP_PEER_1",
            employee_entity_id="ENT_EMP_PEER_1",
            employer_entity_id="ENT_DONOR_1",
            category="per_diem",
            amount_usd=210.0,
            claim_date=date(2026, 2, 10),
            merchant="City Hotel",
            receipt_phash="phash_clean_001",
            source_id="SRC_BANK_01",
        ),
        ExpenseClaim(
            claim_id="EXP_PEER_2",
            employee_entity_id="ENT_EMP_PEER_2",
            employer_entity_id="ENT_DONOR_1",
            category="per_diem",
            amount_usd=230.0,
            claim_date=date(2026, 2, 12),
            merchant="Metro Inn",
            receipt_phash="phash_clean_002",
            source_id="SRC_BANK_01",
        ),
        ExpenseClaim(
            claim_id="EXP_PEER_3",
            employee_entity_id="ENT_EMP_PEER_1",
            employer_entity_id="ENT_DONOR_1",
            category="per_diem",
            amount_usd=225.0,
            claim_date=date(2026, 2, 18),
            merchant="Harbor Suites",
            receipt_phash="phash_clean_003",
            source_id="SRC_BANK_01",
        ),
        ExpenseClaim(
            claim_id="EXP_OUTLIER_DUP_1",
            employee_entity_id="ENT_EMP_INSIDER",
            employer_entity_id="ENT_DONOR_1",
            category="per_diem",
            amount_usd=2_450.0,
            claim_date=date(2026, 2, 20),
            merchant="Grand Luxury Resort",
            receipt_phash="phash_dup_9999",
            approver_id="ENT_EMP_INSIDER",
            source_id="SRC_BANK_01",
        ),
        ExpenseClaim(
            claim_id="EXP_OUTLIER_DUP_2",
            employee_entity_id="ENT_EMP_GHOST",
            employer_entity_id="ENT_DONOR_1",
            category="per_diem",
            amount_usd=240.0,
            claim_date=date(2026, 2, 21),
            merchant="Grand Luxury Resort",
            receipt_phash="phash_dup_9999",
            source_id="SRC_BANK_01",
        ),
    ]
    store.add_expense_claims(expense_claims)

    # Domain O: Crypto UTXO common-input cluster + peel chain + mixer
    base_ts = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    crypto_txs = [
        CryptoTransaction(
            tx_hash="0x_cluster_peel_1",
            chain="BTC",
            block_timestamp=base_ts,
            input_addresses=["bc1q_in_a", "bc1q_in_b", "bc1q_in_c"],
            output_addresses=["bc1q_peel_hop1", "bc1q_cashout_1"],
            output_amounts_usd=[95_000.0, 5_000.0],
            total_value_usd=100_000.0,
            fee_usd=12.0,
            tx_tag="peel",
            source_id="SRC_BANK_01",
        ),
        CryptoTransaction(
            tx_hash="0x_peel_2",
            chain="BTC",
            block_timestamp=base_ts + timedelta(hours=1),
            input_addresses=["bc1q_peel_hop1"],
            output_addresses=["bc1q_peel_hop2", "bc1q_cashout_2"],
            output_amounts_usd=[89_000.0, 6_000.0],
            total_value_usd=95_000.0,
            fee_usd=10.0,
            tx_tag="peel",
            source_id="SRC_BANK_01",
        ),
        CryptoTransaction(
            tx_hash="0x_mixer_3",
            chain="BTC",
            block_timestamp=base_ts + timedelta(hours=2),
            input_addresses=["bc1q_peel_hop2"],
            output_addresses=["bc1q_mixer_exit"],
            output_amounts_usd=[88_500.0],
            total_value_usd=88_500.0,
            fee_usd=25.0,
            tx_tag="mixer",
            source_id="SRC_BANK_01",
        ),
    ]
    store.add_crypto_transactions(crypto_txs)

    # Domain R: VAT/GST carousel cycle + supplier/buyer tax mismatch
    tax_invoices = [
        TaxInvoice(
            invoice_id="VAT_CAR_1",
            seller_entity_id="ENT_RING_1",
            buyer_entity_id="ENT_RING_2",
            invoice_date=date(2026, 3, 2),
            commodity_code="HS-8542",
            net_amount_usd=250_000.0,
            supplier_reported_tax_usd=0.0,
            buyer_claimed_tax_usd=50_000.0,
            is_cross_border=True,
            source_id="SRC_TRADE_01",
        ),
        TaxInvoice(
            invoice_id="VAT_CAR_2",
            seller_entity_id="ENT_RING_2",
            buyer_entity_id="ENT_RING_3",
            invoice_date=date(2026, 3, 3),
            commodity_code="HS-8542",
            net_amount_usd=252_000.0,
            supplier_reported_tax_usd=50_400.0,
            buyer_claimed_tax_usd=50_400.0,
            is_cross_border=True,
            source_id="SRC_TRADE_01",
        ),
        TaxInvoice(
            invoice_id="VAT_CAR_3",
            seller_entity_id="ENT_RING_3",
            buyer_entity_id="ENT_RING_1",
            invoice_date=date(2026, 3, 4),
            commodity_code="HS-8542",
            net_amount_usd=254_000.0,
            supplier_reported_tax_usd=50_800.0,
            buyer_claimed_tax_usd=50_800.0,
            is_cross_border=True,
            source_id="SRC_TRADE_01",
        ),
    ]
    store.add_tax_invoices(tax_invoices)

    # Domain I: 2-year FinancialStatement for ENT_CTRL_1 with elevated Beneish M-Score (> -1.78)
    fin_statements = [
        FinancialStatement(
            statement_id="FS_CTRL1_2024",
            entity_id="ENT_CTRL_1",
            fiscal_year=2024,
            sales=1_000_000.0,
            cogs=600_000.0,
            sga=150_000.0,
            depreciation=50_000.0,
            net_income=120_000.0,
            cfo=130_000.0,
            receivables=120_000.0,
            current_assets=350_000.0,
            ppe=400_000.0,
            total_assets=900_000.0,
            total_debt=200_000.0,
            total_liabilities=300_000.0,
            working_capital=150_000.0,
            retained_earnings=250_000.0,
            ebit=180_000.0,
            market_cap=1_200_000.0,
            source_id="SRC_REG_01",
        ),
        FinancialStatement(
            statement_id="FS_CTRL1_2025",
            entity_id="ENT_CTRL_1",
            fiscal_year=2025,
            sales=1_650_000.0,
            cogs=1_150_000.0,
            sga=210_000.0,
            depreciation=45_000.0,
            net_income=290_000.0,
            cfo=30_000.0,
            receivables=480_000.0,
            current_assets=680_000.0,
            ppe=380_000.0,
            total_assets=1_350_000.0,
            total_debt=350_000.0,
            total_liabilities=520_000.0,
            working_capital=220_000.0,
            retained_earnings=420_000.0,
            ebit=310_000.0,
            market_cap=1_500_000.0,
            source_id="SRC_REG_01",
        ),
    ]
    store.add_financial_statements(fin_statements)

    # Domain S: Rapid sensitive-action burst in audit_log
    for b_idx in range(5):
        store.log_audit(
            action="export",
            target_type="ledger_entries",
            target_id=f"BATCH_{b_idx}",
            actor="USR_ROGUE_09",
        )

    # CM-THF: Cross-modal claims (SSL_INFRA, DOC_METADATA, FILING_CLAIM vs SHIPPING_PROXY / WORKFORCE_PROXY)
    cm_claims = [
        # Shared SSL certificate template across 3 shell/ring entities -> SHARED_SSL_TEMPLATE
        CrossModalClaim(
            claim_id="CMC_SSL_1",
            entity_id="ENT_SHELL_VENDOR",
            modality="SSL_INFRA",
            claim_metric="cert_issuer_template",
            text_excerpt="CN=*.mirage-spv-net.io|Issuer=R3-ZeroSSL-Template",
            period_start=date(2026, 1, 10),
            period_end=date(2026, 3, 1),
            source_doc_id="SRC_REG_01",
        ),
        CrossModalClaim(
            claim_id="CMC_SSL_2",
            entity_id="ENT_RING_1",
            modality="SSL_INFRA",
            claim_metric="cert_issuer_template",
            text_excerpt="CN=*.mirage-spv-net.io|Issuer=R3-ZeroSSL-Template",
            period_start=date(2026, 1, 12),
            period_end=date(2026, 3, 1),
            source_doc_id="SRC_REG_01",
        ),
        CrossModalClaim(
            claim_id="CMC_SSL_3",
            entity_id="ENT_RING_2",
            modality="SSL_INFRA",
            claim_metric="cert_issuer_template",
            text_excerpt="CN=*.mirage-spv-net.io|Issuer=R3-ZeroSSL-Template",
            period_start=date(2026, 1, 14),
            period_end=date(2026, 3, 1),
            source_doc_id="SRC_REG_01",
        ),
        # Co-authored document metadata fingerprint -> CO_AUTHORED_DOC
        CrossModalClaim(
            claim_id="CMC_DOC_1",
            entity_id="ENT_CTRL_1",
            modality="DOC_METADATA",
            claim_metric="doc_author_template",
            text_excerpt="author=a_vance_office|creator=LibreOffice_7.4_X9",
            period_start=date(2026, 2, 1),
            period_end=date(2026, 2, 15),
            source_doc_id="SRC_PROC_01",
        ),
        CrossModalClaim(
            claim_id="CMC_DOC_2",
            entity_id="ENT_CTRL_2",
            modality="DOC_METADATA",
            claim_metric="doc_author_template",
            text_excerpt="author=a_vance_office|creator=LibreOffice_7.4_X9",
            period_start=date(2026, 2, 1),
            period_end=date(2026, 2, 15),
            source_doc_id="SRC_PROC_01",
        ),
        CrossModalClaim(
            claim_id="CMC_DOC_3",
            entity_id="ENT_SHELL_VENDOR",
            modality="DOC_METADATA",
            claim_metric="doc_author_template",
            text_excerpt="author=a_vance_office|creator=LibreOffice_7.4_X9",
            period_start=date(2026, 2, 1),
            period_end=date(2026, 2, 15),
            source_doc_id="SRC_PROC_01",
        ),
        # Cross-modal contradiction 1: Filing +85% revenue growth vs -10% shipping volume
        CrossModalClaim(
            claim_id="CMC_FILING_REV_CTRL1",
            entity_id="ENT_CTRL_1",
            modality="FILING_CLAIM",
            claim_metric="revenue_growth_pct",
            claim_value=85.0,
            period_start=date(2025, 1, 1),
            period_end=date(2025, 12, 31),
            text_excerpt="Annual filing asserts +85% YoY revenue expansion.",
            source_doc_id="SRC_REG_01",
        ),
        CrossModalClaim(
            claim_id="CMC_SHIP_VOL_CTRL1",
            entity_id="ENT_CTRL_1",
            modality="SHIPPING_PROXY",
            claim_metric="shipping_volume_growth_pct",
            claim_value=-10.0,
            period_start=date(2025, 1, 1),
            period_end=date(2025, 12, 31),
            text_excerpt="Customs container manifests show -10% YoY shipping volume.",
            source_doc_id="SRC_TRADE_01",
        ),
        # Cross-modal contradiction 2: 1 employee vs $5M tender capacity
        CrossModalClaim(
            claim_id="CMC_WORKFORCE_SHELL",
            entity_id="ENT_SHELL_VENDOR",
            modality="WORKFORCE_PROXY",
            claim_metric="employee_count",
            claim_value=1.0,
            period_start=date(2026, 1, 1),
            period_end=date(2026, 3, 31),
            text_excerpt="Registry filing lists 1 employee despite $5M infrastructure tender.",
            source_doc_id="SRC_REG_01",
        ),
        CrossModalClaim(
            claim_id="CMC_TENDER_SHELL",
            entity_id="ENT_SHELL_VENDOR",
            modality="FILING_CLAIM",
            claim_metric="contract_value_usd",
            claim_value=5_000_000.0,
            period_start=date(2026, 1, 1),
            period_end=date(2026, 3, 31),
            text_excerpt="Awarded $5,000,000 supply tender requiring 50+ operational staff.",
            source_doc_id="SRC_PROC_01",
        ),
    ]
    store.add_cross_modal_claims(cm_claims)

    # CM-THF: Synchronized MediaMention -> MarketTickOrSeries lead-lag bursts (1-4h lag across 8 episodes)
    hawkes_origin = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
    episode_hours = [48, 120, 192, 264, 336, 408, 480, 552]
    spike_hour_set = {h + 2: idx for idx, h in enumerate(episode_hours)}

    media_mentions: list[MediaMention] = []
    for idx, ep_h in enumerate(episode_hours):
        m_ts = hawkes_origin + timedelta(hours=ep_h)
        media_mentions.append(
            MediaMention(
                mention_id=f"MM_HAWKES_{idx}",
                query="Apex Logistics Ltd",
                title=f"Apex Logistics Ltd announces strategic expansion tranche #{idx + 1}",
                url=f"https://example-news.invalid/apex-logistics-{idx + 1}",
                domain="example-news.invalid",
                seendate=m_ts.isoformat(),
                language="en",
                source_country="US",
                content="Apex Logistics Ltd promotional press release ahead of market session.",
                source_id="SRC_MEDIA_01",
                recorded_at=m_ts,
            )
        )
    store.add_media_mentions(media_mentions)

    market_series: list[MarketTickOrSeries] = []
    for step_idx in range(150):
        cur_h = step_idx * 4
        ts = hawkes_origin + timedelta(hours=cur_h)
        # Check if an episode spike falls in [cur_h, cur_h + 4)
        base_price = 100.0 + rng.uniform(-0.4, 0.4)
        base_vol = 10_000.0 + rng.uniform(-800.0, 800.0)
        market_series.append(
            MarketTickOrSeries(
                series_id=f"MTS_BASE_{step_idx}",
                entity_id="ENT_CTRL_1",
                ticker_or_symbol="APEXL",
                timestamp=ts,
                price=round(base_price, 2),
                volume=round(base_vol, 1),
                source_doc_id="SRC_BANK_01",
            )
        )
    for ep_idx, ep_h in enumerate(episode_hours):
        lag_h = 1 + (ep_idx % 3)  # 1 to 3 hours after media mention
        s_ts = hawkes_origin + timedelta(hours=ep_h + lag_h)
        market_series.append(
            MarketTickOrSeries(
                series_id=f"MTS_SPIKE_{ep_idx}",
                entity_id="ENT_CTRL_1",
                ticker_or_symbol="APEXL",
                timestamp=s_ts,
                price=round(115.0 + ep_idx * 0.5, 2),
                volume=145_000.0,
                source_doc_id="SRC_BANK_01",
            )
        )
    store.add_market_series(market_series)

    return {
        "entities": len(entities),
        "relationships": len(rels),
        "money_records": len(money_records),
        "trade_documents": len(trade_docs),
        "procurement_tenders": len(tenders),
        "ledger_entries": len(ledger_entries),
        "payroll_records": len(payroll_records),
        "expense_claims": len(expense_claims),
        "crypto_transactions": len(crypto_txs),
        "tax_invoices": len(tax_invoices),
        "financial_statements": len(fin_statements),
        "cross_modal_claims": len(cm_claims),
        "media_mentions": len(media_mentions),
        "market_series": len(market_series),
    }
