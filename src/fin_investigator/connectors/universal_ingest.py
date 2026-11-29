"""Universal schema-mapper ingestion for arbitrary CSVs and FollowTheMoney (.ijson) streams."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from fin_investigator.models.schemas import (
    CryptoTransaction,
    Entity,
    EntityType,
    EvidenceTier,
    ExpenseClaim,
    LedgerEntry,
    MoneyRecord,
    MoneyStatus,
    PayrollRecord,
    Relationship,
    RelationshipType,
    SourceDocument,
    TaxInvoice,
)
from fin_investigator.store.db import ForensicStore


def _make_entity_id(name: str) -> str:
    return f"ENT_{hashlib.md5(name.strip().lower().encode('utf-8')).hexdigest()[:10]}"


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    s = str(val).replace(",", "").replace("$", "").strip()
    try:
        return float(s)
    except ValueError:
        return default


def _safe_date(val: Any) -> date:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return date.today()
    s = str(val).strip()
    if not s:
        return date.today()
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        try:
            return pd.to_datetime(s).date()
        except Exception:
            return date.today()


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    try:
        return int(float(str(val).strip()))
    except ValueError:
        return default


def _safe_bool(val: Any, default: bool = False) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n", ""):
        return False
    return default


def _safe_datetime(val: Any) -> datetime:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return datetime.now(timezone.utc)
    s = str(val).strip()
    if not s:
        return datetime.now(timezone.utc)
    try:
        dt = pd.to_datetime(s, utc=True)
        return dt.to_pydatetime()
    except Exception:
        return datetime.now(timezone.utc)


def _parse_addr_list(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except ValueError:
            pass
    sep = ";" if ";" in s else ","
    return [part.strip() for part in s.split(sep) if part.strip()]


def ingest_mapped_dataframe(
    store: ForensicStore,
    df: pd.DataFrame,
    target_kind: str,
    col_map: dict[str, str],
    source_title: str = "User Dataset Import",
    raw_bytes: bytes | None = None,
) -> dict[str, int]:
    """Ingest any DataFrame into FinInvestigator using a flexible column mapping.

    target_kind:
      - 'transactions': maps source, target, amount, [date, status, purpose, currency]
      - 'ownership': maps owner, target, [ownership_pct, role]
      - 'ledger': maps entity, amount, [date, account_code, counterparty, preparer, approver, invoice_number, approval_limit]
      - 'payroll': maps employee, gross_pay, [employer, role, department, pay_period, pay_date, bank_account, hr_status, leave_days_taken, attendance_days]
      - 'expenses': maps employee, amount, [employer, category, claim_date, merchant, receipt_phash, approver]
      - 'tax_invoices': maps seller, buyer, net_amount, [invoice_date, commodity_code, supplier_reported_tax, buyer_claimed_tax, is_cross_border]
      - 'crypto': maps input_addresses/source, output_addresses/target, total_value_usd/amount, [tx_hash, chain, block_timestamp, output_amounts_usd, fee_usd, tx_tag]
    """
    digest = (
        hashlib.sha256(raw_bytes).hexdigest()
        if raw_bytes is not None
        else hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()
    )
    src_id = f"USR_IMP_{digest[:10]}"
    store.add_source_documents(
        [
            SourceDocument(
                source_id=src_id,
                title=source_title,
                source_type="user_upload",
                sha256=digest,
            )
        ]
    )

    entities: dict[str, Entity] = {}
    rels: list[Relationship] = []
    money_records: list[MoneyRecord] = []
    ledger_entries: list[LedgerEntry] = []
    payroll_records: list[PayrollRecord] = []
    expense_claims: list[ExpenseClaim] = []
    tax_invoices: list[TaxInvoice] = []
    crypto_transactions: list[CryptoTransaction] = []

    if target_kind == "transactions":
        src_col = col_map["source"]
        dst_col = col_map["target"]
        amt_col = col_map["amount"]
        dt_col = col_map.get("date")
        st_col = col_map.get("status")
        purp_col = col_map.get("purpose")
        curr_col = col_map.get("currency")

        valid_statuses = {s.value for s in MoneyStatus}

        for idx, row in df.iterrows():
            s_name = str(row.get(src_col) or "").strip()
            t_name = str(row.get(dst_col) or "").strip()
            if not s_name or not t_name:
                continue
            s_id = _make_entity_id(s_name)
            t_id = _make_entity_id(t_name)
            entities[s_id] = Entity(
                entity_id=s_id, name=s_name, entity_type=EntityType.ORGANIZATION, source_id=src_id
            )
            entities[t_id] = Entity(
                entity_id=t_id, name=t_name, entity_type=EntityType.ORGANIZATION, source_id=src_id
            )

            amt = _safe_float(row.get(amt_col))
            dt = _safe_date(row.get(dt_col)) if dt_col else date.today()
            raw_st = str(row.get(st_col) or "paid").strip().lower() if st_col else "paid"
            status = MoneyStatus(raw_st) if raw_st in valid_statuses else MoneyStatus.PAID
            purpose = str(row.get(purp_col))[:160] if purp_col and pd.notna(row.get(purp_col)) else None
            curr = str(row.get(curr_col) or "USD").strip().upper() if curr_col else "USD"

            rels.append(
                Relationship(
                    rel_id=f"IMP_REL_{digest[:6]}_{idx}",
                    source_entity_id=s_id,
                    target_entity_id=t_id,
                    rel_type=RelationshipType.PAYMENT,
                    amount_usd=amt,
                    event_date=dt,
                    source_id=src_id,
                )
            )
            money_records.append(
                MoneyRecord(
                    record_id=f"IMP_MR_{digest[:6]}_{idx}",
                    source_entity_id=s_id,
                    target_entity_id=t_id,
                    status=status,
                    amount=amt,
                    currency=curr,
                    amount_usd=amt,
                    event_date=dt,
                    purpose=purpose,
                    source_id=src_id,
                )
            )

    elif target_kind == "ownership":
        own_col = col_map["owner"]
        tgt_col = col_map["target"]
        pct_col = col_map.get("ownership_pct")
        role_col = col_map.get("role")
        for idx, row in df.iterrows():
            o_name = str(row.get(own_col) or "").strip()
            t_name = str(row.get(tgt_col) or "").strip()
            if not o_name or not t_name:
                continue
            o_id = _make_entity_id(o_name)
            t_id = _make_entity_id(t_name)
            entities[o_id] = Entity(entity_id=o_id, name=o_name, entity_type=EntityType.PERSON, source_id=src_id)
            entities[t_id] = Entity(entity_id=t_id, name=t_name, entity_type=EntityType.ORGANIZATION, source_id=src_id)
            pct = _safe_float(row.get(pct_col), default=100.0) if pct_col else 100.0
            role = str(row.get(role_col)) if role_col and pd.notna(row.get(role_col)) else None
            rels.append(
                Relationship(
                    rel_id=f"IMP_OWN_{digest[:6]}_{idx}",
                    source_entity_id=o_id,
                    target_entity_id=t_id,
                    rel_type=RelationshipType.OWNERSHIP,
                    ownership_pct=pct,
                    role=role,
                    source_id=src_id,
                )
            )

    elif target_kind == "ledger":
        ent_col = col_map["entity"]
        amt_col = col_map["amount"]
        dt_col = col_map.get("date")
        cp_col = col_map.get("counterparty")
        acct_col = col_map.get("account_code")
        prep_col = col_map.get("preparer")
        app_col = col_map.get("approver")
        inv_col = col_map.get("invoice_number")
        lim_col = col_map.get("approval_limit")

        for idx, row in df.iterrows():
            e_name = str(row.get(ent_col) or "").strip()
            if not e_name:
                continue
            e_id = _make_entity_id(e_name)
            entities[e_id] = Entity(entity_id=e_id, name=e_name, entity_type=EntityType.ORGANIZATION, source_id=src_id)

            cp_id = None
            if cp_col and pd.notna(row.get(cp_col)):
                cp_name = str(row.get(cp_col)).strip()
                if cp_name:
                    cp_id = _make_entity_id(cp_name)
                    entities[cp_id] = Entity(entity_id=cp_id, name=cp_name, entity_type=EntityType.ORGANIZATION, source_id=src_id)

            ledger_entries.append(
                LedgerEntry(
                    entry_id=f"IMP_LE_{digest[:6]}_{idx}",
                    entity_id=e_id,
                    account_code=str(row.get(acct_col) or "GENERAL") if acct_col else "GENERAL",
                    counterparty_id=cp_id,
                    amount_usd=_safe_float(row.get(amt_col)),
                    posting_date=_safe_date(row.get(dt_col)) if dt_col else date.today(),
                    preparer_id=str(row.get(prep_col) or "UNKNOWN") if prep_col else "UNKNOWN",
                    approver_id=str(row.get(app_col)) if app_col and pd.notna(row.get(app_col)) else None,
                    invoice_number=str(row.get(inv_col)) if inv_col and pd.notna(row.get(inv_col)) else None,
                    approval_limit_usd=_safe_float(row.get(lim_col)) if lim_col and pd.notna(row.get(lim_col)) else None,
                    source_id=src_id,
                )
            )

    elif target_kind == "payroll":
        emp_col = col_map["employee"]
        er_col = col_map.get("employer")
        pay_col = col_map.get("gross_pay") or col_map["amount"]
        dt_col = col_map.get("pay_date") or col_map.get("date")
        pp_col = col_map.get("pay_period")
        role_col = col_map.get("role")
        dept_col = col_map.get("department")
        bank_col = col_map.get("bank_account")
        status_col = col_map.get("hr_status")
        leave_col = col_map.get("leave_days_taken")
        att_col = col_map.get("attendance_days")

        for idx, row in df.iterrows():
            emp_name = str(row.get(emp_col) or "").strip()
            if not emp_name:
                continue
            emp_id = _make_entity_id(emp_name)
            er_name = str(row.get(er_col) or "Default Employer").strip() if er_col else "Default Employer"
            er_id = _make_entity_id(er_name)
            bank_acct = str(row.get(bank_col)).strip() if bank_col and pd.notna(row.get(bank_col)) else None

            entities[emp_id] = Entity(
                entity_id=emp_id,
                name=emp_name,
                entity_type=EntityType.EMPLOYEE,
                bank_account=bank_acct,
                source_id=src_id,
            )
            entities[er_id] = Entity(
                entity_id=er_id,
                name=er_name,
                entity_type=EntityType.ORGANIZATION,
                source_id=src_id,
            )
            p_dt = _safe_date(row.get(dt_col)) if dt_col else date.today()
            p_period = (
                str(row.get(pp_col)).strip()
                if pp_col and pd.notna(row.get(pp_col))
                else p_dt.strftime("%Y-%m")
            )
            payroll_records.append(
                PayrollRecord(
                    record_id=f"IMP_PR_{digest[:6]}_{idx}",
                    employee_entity_id=emp_id,
                    employer_entity_id=er_id,
                    role=str(row.get(role_col) or "staff").strip() if role_col and pd.notna(row.get(role_col)) else "staff",
                    department=str(row.get(dept_col)).strip() if dept_col and pd.notna(row.get(dept_col)) else None,
                    pay_period=p_period,
                    pay_date=p_dt,
                    gross_pay_usd=_safe_float(row.get(pay_col)),
                    bank_account=bank_acct,
                    hr_status=str(row.get(status_col) or "active").strip().lower() if status_col and pd.notna(row.get(status_col)) else "active",
                    leave_days_taken=_safe_int(row.get(leave_col), 0) if leave_col else 0,
                    attendance_days=_safe_int(row.get(att_col), 20) if att_col else 20,
                    source_id=src_id,
                )
            )

    elif target_kind == "expenses":
        emp_col = col_map["employee"]
        er_col = col_map.get("employer")
        amt_col = col_map["amount"]
        dt_col = col_map.get("claim_date") or col_map.get("date")
        cat_col = col_map.get("category")
        merch_col = col_map.get("merchant")
        phash_col = col_map.get("receipt_phash")
        app_col = col_map.get("approver")

        for idx, row in df.iterrows():
            emp_name = str(row.get(emp_col) or "").strip()
            if not emp_name:
                continue
            emp_id = _make_entity_id(emp_name)
            er_name = str(row.get(er_col) or "Default Employer").strip() if er_col else "Default Employer"
            er_id = _make_entity_id(er_name)
            entities[emp_id] = Entity(entity_id=emp_id, name=emp_name, entity_type=EntityType.EMPLOYEE, source_id=src_id)
            entities[er_id] = Entity(entity_id=er_id, name=er_name, entity_type=EntityType.ORGANIZATION, source_id=src_id)
            expense_claims.append(
                ExpenseClaim(
                    claim_id=f"IMP_EXP_{digest[:6]}_{idx}",
                    employee_entity_id=emp_id,
                    employer_entity_id=er_id,
                    category=str(row.get(cat_col) or "per_diem").strip() if cat_col and pd.notna(row.get(cat_col)) else "per_diem",
                    amount_usd=_safe_float(row.get(amt_col)),
                    claim_date=_safe_date(row.get(dt_col)) if dt_col else date.today(),
                    merchant=str(row.get(merch_col)).strip() if merch_col and pd.notna(row.get(merch_col)) else None,
                    receipt_phash=str(row.get(phash_col)).strip() if phash_col and pd.notna(row.get(phash_col)) else None,
                    approver_id=str(row.get(app_col)).strip() if app_col and pd.notna(row.get(app_col)) else None,
                    source_id=src_id,
                )
            )

    elif target_kind == "tax_invoices":
        seller_col = col_map["seller"]
        buyer_col = col_map["buyer"]
        amt_col = col_map.get("net_amount") or col_map["amount"]
        dt_col = col_map.get("invoice_date") or col_map.get("date")
        comm_col = col_map.get("commodity_code")
        sup_tax_col = col_map.get("supplier_reported_tax")
        buy_tax_col = col_map.get("buyer_claimed_tax")
        xb_col = col_map.get("is_cross_border")

        for idx, row in df.iterrows():
            s_name = str(row.get(seller_col) or "").strip()
            b_name = str(row.get(buyer_col) or "").strip()
            if not s_name or not b_name:
                continue
            s_id = _make_entity_id(s_name)
            b_id = _make_entity_id(b_name)
            entities[s_id] = Entity(entity_id=s_id, name=s_name, entity_type=EntityType.ORGANIZATION, source_id=src_id)
            entities[b_id] = Entity(entity_id=b_id, name=b_name, entity_type=EntityType.ORGANIZATION, source_id=src_id)
            net_amt = _safe_float(row.get(amt_col))
            inv_dt = _safe_date(row.get(dt_col)) if dt_col else date.today()
            tax_invoices.append(
                TaxInvoice(
                    invoice_id=f"IMP_TAX_{digest[:6]}_{idx}",
                    seller_entity_id=s_id,
                    buyer_entity_id=b_id,
                    invoice_date=inv_dt,
                    commodity_code=str(row.get(comm_col) or "GEN").strip() if comm_col and pd.notna(row.get(comm_col)) else "GEN",
                    net_amount_usd=net_amt,
                    supplier_reported_tax_usd=_safe_float(row.get(sup_tax_col)) if sup_tax_col else 0.0,
                    buyer_claimed_tax_usd=_safe_float(row.get(buy_tax_col)) if buy_tax_col else 0.0,
                    is_cross_border=_safe_bool(row.get(xb_col)) if xb_col else False,
                    source_id=src_id,
                )
            )
            rels.append(
                Relationship(
                    rel_id=f"IMP_TAXREL_{digest[:6]}_{idx}",
                    source_entity_id=s_id,
                    target_entity_id=b_id,
                    rel_type=RelationshipType.TAX_INVOICE,
                    amount_usd=net_amt,
                    event_date=inv_dt,
                    source_id=src_id,
                )
            )

    elif target_kind == "crypto":
        hash_col = col_map.get("tx_hash")
        in_col = col_map.get("input_addresses") or col_map["source"]
        out_col = col_map.get("output_addresses") or col_map["target"]
        val_col = col_map.get("total_value_usd") or col_map["amount"]
        out_amt_col = col_map.get("output_amounts_usd")
        ts_col = col_map.get("block_timestamp") or col_map.get("date")
        chain_col = col_map.get("chain")
        fee_col = col_map.get("fee_usd")
        tag_col = col_map.get("tx_tag")

        for idx, row in df.iterrows():
            in_addrs = _parse_addr_list(row.get(in_col))
            out_addrs = _parse_addr_list(row.get(out_col))
            if not in_addrs and not out_addrs:
                continue
            chain = str(row.get(chain_col) or "BTC").strip().upper() if chain_col and pd.notna(row.get(chain_col)) else "BTC"
            total_val = _safe_float(row.get(val_col))
            if out_amt_col and pd.notna(row.get(out_amt_col)):
                raw_amts = _parse_addr_list(row.get(out_amt_col))
                out_amts = [_safe_float(a) for a in raw_amts]
            elif out_addrs:
                per_out = round(total_val / len(out_addrs), 2)
                out_amts = [per_out] * len(out_addrs)
            else:
                out_amts = []

            for addr in in_addrs + out_addrs:
                eid = f"CRYPTO_{chain}_{addr}"
                entities[eid] = Entity(
                    entity_id=eid,
                    name=addr,
                    entity_type=EntityType.CRYPTO_WALLET,
                    source_id=src_id,
                )

            tx_hash = (
                str(row.get(hash_col)).strip()
                if hash_col and pd.notna(row.get(hash_col)) and str(row.get(hash_col)).strip()
                else f"IMP_CTX_{digest[:8]}_{idx}"
            )
            block_dt = _safe_datetime(row.get(ts_col)) if ts_col else datetime.now(timezone.utc)
            crypto_transactions.append(
                CryptoTransaction(
                    tx_hash=tx_hash,
                    chain=chain,
                    block_timestamp=block_dt,
                    input_addresses=in_addrs,
                    output_addresses=out_addrs,
                    output_amounts_usd=out_amts,
                    total_value_usd=total_val,
                    fee_usd=_safe_float(row.get(fee_col)) if fee_col else 0.0,
                    tx_tag=str(row.get(tag_col)).strip() if tag_col and pd.notna(row.get(tag_col)) else None,
                    source_id=src_id,
                )
            )
            if in_addrs:
                in_eid = f"CRYPTO_{chain}_{in_addrs[0]}"
                for o_idx, out_addr in enumerate(out_addrs):
                    out_eid = f"CRYPTO_{chain}_{out_addr}"
                    amt_edge = out_amts[o_idx] if o_idx < len(out_amts) else total_val
                    rels.append(
                        Relationship(
                            rel_id=f"IMP_CREL_{digest[:6]}_{idx}_{o_idx}",
                            source_entity_id=in_eid,
                            target_entity_id=out_eid,
                            rel_type=RelationshipType.CRYPTO_TRANSFER,
                            amount_usd=amt_edge,
                            event_date=block_dt.date(),
                            source_id=src_id,
                        )
                    )

    if entities:
        store.add_entities(list(entities.values()))
    if rels:
        store.add_relationships(rels)
    if money_records:
        store.add_money_records(money_records)
    if ledger_entries:
        store.add_ledger_entries(ledger_entries)
    if payroll_records:
        store.add_payroll_records(payroll_records)
    if expense_claims:
        store.add_expense_claims(expense_claims)
    if tax_invoices:
        store.add_tax_invoices(tax_invoices)
    if crypto_transactions:
        store.add_crypto_transactions(crypto_transactions)

    counts = {
        "entities": len(entities),
        "relationships": len(rels),
        "money_records": len(money_records),
        "ledger_entries": len(ledger_entries),
        "payroll_records": len(payroll_records),
        "expense_claims": len(expense_claims),
        "tax_invoices": len(tax_invoices),
        "crypto_transactions": len(crypto_transactions),
    }
    store.log_audit("universal_ingest", target_kind, src_id, counts)
    return counts


def ingest_ftm_ijson(
    store: ForensicStore,
    ijson_path: str | Path,
) -> dict[str, int]:
    """Ingest FollowTheMoney (.ijson / JSON-lines) entities from OCCRP Aleph, OpenSanctions, or Zavod."""
    path = Path(ijson_path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    src_id = f"FTM_{path.stem}_{digest[:8]}"
    store.add_source_documents(
        [
            SourceDocument(
                source_id=src_id,
                title=f"FollowTheMoney Stream: {path.name}",
                source_type="ftm_ijson",
                sha256=digest,
                uri=str(path.resolve()),
            )
        ]
    )

    entities: list[Entity] = []
    rels: list[Relationship] = []

    schema_to_type = {
        "Person": EntityType.PERSON,
        "Company": EntityType.ORGANIZATION,
        "Organization": EntityType.ORGANIZATION,
        "PublicBody": EntityType.GOVERNMENT,
        "LegalEntity": EntityType.ORGANIZATION,
        "BankAccount": EntityType.BANK_ACCOUNT,
        "Address": EntityType.ADDRESS,
    }

    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        schema = obj.get("schema", "")
        props = obj.get("properties", {})
        eid = str(obj.get("id", ""))

        if schema in schema_to_type:
            names = props.get("name") or props.get("title") or [eid]
            entities.append(
                Entity(
                    entity_id=eid,
                    name=str(names[0]),
                    entity_type=schema_to_type[schema],
                    jurisdiction=(props.get("jurisdiction") or props.get("country") or [None])[0],
                    registration_number=(props.get("registrationNumber") or [None])[0],
                    tax_id=(props.get("taxNumber") or [None])[0],
                    address=(props.get("address") or [None])[0],
                    source_id=src_id,
                    evidence_tier=EvidenceTier.DOCUMENTED,
                )
            )
        elif schema in ("Ownership", "Directorship", "Payment", "Sanction"):
            if schema == "Ownership":
                srcs = props.get("owner") or []
                tgts = props.get("asset") or []
                rtype = RelationshipType.OWNERSHIP
            elif schema == "Directorship":
                srcs = props.get("director") or []
                tgts = props.get("organization") or []
                rtype = RelationshipType.DIRECTORSHIP
            elif schema == "Payment":
                srcs = props.get("payer") or []
                tgts = props.get("beneficiary") or []
                rtype = RelationshipType.PAYMENT
            else:
                srcs = props.get("entity") or []
                tgts = props.get("entity") or []
                rtype = RelationshipType.POLICY_EVENT

            for s in srcs:
                for t in tgts:
                    rels.append(
                        Relationship(
                            rel_id=f"FTM_{eid}_{s}_{t}"[:40],
                            source_entity_id=str(s),
                            target_entity_id=str(t),
                            rel_type=rtype,
                            ownership_pct=_safe_float((props.get("percentage") or [None])[0], default=100.0)
                            if schema == "Ownership"
                            else None,
                            amount_usd=_safe_float((props.get("amountUsd") or props.get("amount") or [None])[0])
                            if schema == "Payment"
                            else None,
                            source_id=src_id,
                            evidence_tier=EvidenceTier.DOCUMENTED,
                            notes=f"FtM {schema}",
                        )
                    )

    if entities:
        store.add_entities(entities)
    if rels:
        store.add_relationships(rels)
    return {"entities": len(entities), "relationships": len(rels)}
