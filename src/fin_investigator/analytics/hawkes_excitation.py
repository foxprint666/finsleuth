"""CM-THF: Bivariate Hawkes point-process excitation detector (Media/Social -> Market/Crypto)."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fin_investigator.models.schemas import Alert, EvidenceTier, NullModelRun
from fin_investigator.utils_graph import build_entity_lookup


def _parse_ts_utc(value: Any) -> datetime | None:
    """Parse an ISO / GDELT / pandas timestamp into a timezone-aware UTC datetime."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() in ("nat", "none", "nan"):
        return None
    ts = pd.to_datetime(s, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.to_pydatetime()


def _extract_media_timestamps(media_df: pd.DataFrame) -> list[tuple[datetime, str]]:
    """Extract (timestamp_utc, searchable_text) pairs from media_df."""
    if media_df is None or media_df.empty:
        return []
    out: list[tuple[datetime, str]] = []
    for _, row in media_df.iterrows():
        dt = _parse_ts_utc(row.get("seendate")) or _parse_ts_utc(row.get("recorded_at"))
        if dt is None:
            continue
        text = " ".join(
            str(row.get(col) or "")
            for col in ("query", "title", "content")
        ).lower()
        out.append((dt, text))
    return out


def _extract_market_spikes(
    market_df: pd.DataFrame | None,
    crypto_df: pd.DataFrame | None,
    std_threshold: float = 1.5,
) -> dict[str, list[datetime]]:
    """Extract per-entity spike timestamps from market_df (>1.5 std volume/price jumps) and crypto_df bursts."""
    spikes_by_entity: dict[str, list[datetime]] = {}

    if market_df is not None and not market_df.empty:
        df = market_df.copy()
        df["_ts"] = df["timestamp"].apply(_parse_ts_utc)
        df = df.dropna(subset=["_ts"]).sort_values("_ts")
        if not df.empty:
            group_col = "entity_id" if "entity_id" in df.columns else "ticker_or_symbol"
            for key, grp in df.groupby(group_col):
                eid = str(key)
                grp = grp.sort_values("_ts").reset_index(drop=True)
                vol = pd.to_numeric(grp["volume"], errors="coerce").fillna(0.0)
                price = pd.to_numeric(grp["price"], errors="coerce").fillna(0.0)
                ret = price.pct_change().abs().fillna(0.0)

                vol_std = float(vol.std(ddof=0)) if len(vol) > 1 else 0.0
                ret_std = float(ret.std(ddof=0)) if len(ret) > 1 else 0.0
                vol_cut = float(vol.mean()) + std_threshold * vol_std
                ret_cut = float(ret.mean()) + std_threshold * ret_std

                mask = pd.Series(False, index=grp.index)
                if vol_std > 0:
                    mask = mask | (vol > vol_cut)
                if ret_std > 0:
                    mask = mask | (ret > ret_cut)

                ts_list = [ts for ts, is_spike in zip(grp["_ts"], mask) if is_spike]
                if ts_list:
                    spikes_by_entity.setdefault(eid, []).extend(ts_list)

    if crypto_df is not None and not crypto_df.empty:
        cdf = crypto_df.copy()
        cdf["_ts"] = cdf["block_timestamp"].apply(_parse_ts_utc)
        cdf = cdf.dropna(subset=["_ts"]).sort_values("_ts")
        if not cdf.empty:
            vals = pd.to_numeric(cdf["total_value_usd"], errors="coerce").fillna(0.0)
            val_std = float(vals.std(ddof=0)) if len(vals) > 1 else 0.0
            val_cut = float(vals.mean()) + std_threshold * val_std
            ts_list = (
                [ts for ts, v in zip(cdf["_ts"], vals) if v > val_cut]
                if val_std > 0
                else list(cdf["_ts"])
            )
            if ts_list:
                spikes_by_entity.setdefault("CRYPTO_NETWORK", []).extend(ts_list)

    return {k: sorted(v) for k, v in spikes_by_entity.items() if v}


def _hawkes_target_nll(
    params: np.ndarray,
    events: list[tuple[float, int]],
    n_stream0: int,
    n_stream1: int,
    t_end: float,
    decay_sum0: float | None = None,
) -> float:
    """Negative log-likelihood for target stream 1 in a bivariate exponential-kernel Hawkes process.

    lambda_1(t) = mu_1 + beta * (alpha_10 * R_0(t) + alpha_11 * R_1(t))
    where alpha_10 is the Media->Market branching ratio and alpha_11 is Market->Market self-excitation.
    """
    mu1, alpha10, alpha11, beta = float(params[0]), float(params[1]), float(params[2]), float(params[3])
    if mu1 <= 0 or alpha10 < 0 or alpha11 < 0 or beta <= 0:
        return 1e12

    r0 = 0.0
    r1 = 0.0
    t_prev = 0.0
    ll = 0.0
    comp0 = 0.0
    comp1 = 0.0

    for t_curr, etype in events:
        dt = t_curr - t_prev
        if dt > 0.0:
            decay = math.exp(-beta * dt)
            r0 *= decay
            r1 *= decay
            t_prev = t_curr
        if etype == 1:
            lam = mu1 + beta * (alpha10 * r0 + alpha11 * r1)
            ll += math.log(max(lam, 1e-12))
            r1 += 1.0
            comp1 += 1.0 - math.exp(-beta * max(0.0, t_end - t_curr))
        else:
            r0 += 1.0
            comp0 += 1.0 - math.exp(-beta * max(0.0, t_end - t_curr))

    integral = mu1 * t_end + alpha10 * comp0 + alpha11 * comp1
    return -(ll - integral)


def _fit_bivariate_hawkes_mle(
    t0_hours: list[float],
    t1_hours: list[float],
    t_end: float,
) -> dict[str, float]:
    """Fit bivariate exponential-kernel Hawkes parameters via L-BFGS-B MLE with EM fallback."""
    events: list[tuple[float, int]] = sorted(
        [(t, 0) for t in t0_hours] + [(t, 1) for t in t1_hours],
        key=lambda x: (x[0], x[1]),
    )
    n0 = len(t0_hours)
    n1 = len(t1_hours)
    base_rate1 = max(1e-4, n1 / max(t_end, 1.0))

    best_res = None
    for init_beta in (0.35, 1.0):
        x0 = np.array([base_rate1 * 0.5, 0.25, 0.1, init_beta], dtype=float)
        bounds = [(1e-5, base_rate1 * 5.0 + 1.0), (0.0, 0.98), (0.0, 0.98), (0.05, 5.0)]
        res = minimize(
            _hawkes_target_nll,
            x0,
            args=(events, n0, n1, t_end),
            method="L-BFGS-B",
            bounds=bounds,
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    if best_res is not None and np.isfinite(best_res.fun):
        mu1, alpha10, alpha11, beta = [float(v) for v in best_res.x]
        return {
            "mu_1": mu1,
            "alpha_10": alpha10,
            "alpha_11": alpha11,
            "beta": beta,
            "nll": float(best_res.fun),
        }

    # Calibrated EM fallback at fixed beta=0.5
    return _fit_hawkes_em_fixed_beta(t0_hours, t1_hours, t_end, beta=0.5, iterations=15)


def _fit_hawkes_em_fixed_beta(
    t0_hours: list[float],
    t1_hours: list[float],
    t_end: float,
    beta: float = 0.5,
    iterations: int = 12,
) -> dict[str, float]:
    """Fast O(N) EM estimator for (mu_1, alpha_10, alpha_11) at fixed decay beta."""
    events: list[tuple[float, int]] = sorted(
        [(t, 0) for t in t0_hours] + [(t, 1) for t in t1_hours],
        key=lambda x: (x[0], x[1]),
    )
    n1 = len(t1_hours)
    mu1 = max(1e-4, (n1 / max(t_end, 1.0)) * 0.6)
    alpha10 = 0.2
    alpha11 = 0.1

    denom0 = max(1e-6, sum(1.0 - math.exp(-beta * max(0.0, t_end - t)) for t in t0_hours))
    denom1 = max(1e-6, sum(1.0 - math.exp(-beta * max(0.0, t_end - t)) for t in t1_hours))

    for _ in range(iterations):
        r0 = 0.0
        r1 = 0.0
        t_prev = 0.0
        sum_bg = 0.0
        sum_0 = 0.0
        sum_1 = 0.0
        for t_curr, etype in events:
            dt = t_curr - t_prev
            if dt > 0.0:
                decay = math.exp(-beta * dt)
                r0 *= decay
                r1 *= decay
                t_prev = t_curr
            if etype == 1:
                c0 = alpha10 * beta * r0
                c1 = alpha11 * beta * r1
                lam = max(1e-12, mu1 + c0 + c1)
                sum_bg += mu1 / lam
                sum_0 += c0 / lam
                sum_1 += c1 / lam
                r1 += 1.0
            else:
                r0 += 1.0
        mu1 = max(1e-5, sum_bg / max(t_end, 1.0))
        alpha10 = min(0.98, max(0.0, sum_0 / denom0))
        alpha11 = min(0.98, max(0.0, sum_1 / denom1))

    return {
        "mu_1": mu1,
        "alpha_10": alpha10,
        "alpha_11": alpha11,
        "beta": beta,
        "nll": 0.0,
    }


def _circular_shift_hawkes_null(
    observed_alpha10: float,
    t0_hours: list[float],
    t1_hours: list[float],
    t_end: float,
    beta: float,
    iterations: int = 100,
    seed: int = 42,
) -> NullModelRun:
    """Validate Media->Market branching ratio against circular time-shift permutations."""
    rng = np.random.default_rng(seed)
    if iterations <= 0 or t_end <= 0 or not t0_hours or not t1_hours:
        return NullModelRun(
            null_model_type="circular_time_shift",
            iterations=0,
            seed=seed,
            observed_statistic=round(observed_alpha10, 6),
            null_mean=0.0,
            null_std=0.0,
            percentile=50.0,
            p_value=1.0,
        )

    null_alphas: list[float] = []
    t1_arr = np.array(t1_hours, dtype=float)
    for _ in range(iterations):
        shift = float(rng.uniform(0.05 * t_end, 0.95 * t_end))
        shifted_t1 = sorted(((t1_arr + shift) % t_end).tolist())
        fit_null = _fit_hawkes_em_fixed_beta(t0_hours, shifted_t1, t_end, beta=beta, iterations=10)
        null_alphas.append(fit_null["alpha_10"])

    arr = np.array(null_alphas, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    pct = float(np.mean(arr <= observed_alpha10) * 100.0)
    p_val = float((1 + np.sum(arr >= observed_alpha10)) / (1 + len(arr)))
    return NullModelRun(
        null_model_type="circular_time_shift",
        iterations=iterations,
        seed=seed,
        observed_statistic=round(observed_alpha10, 6),
        null_mean=round(mean, 6),
        null_std=round(std, 6),
        percentile=round(pct, 2),
        p_value=round(p_val, 6),
    )


def detect_hawkes_excitation(
    entities_df: pd.DataFrame,
    media_df: pd.DataFrame,
    market_df: pd.DataFrame,
    crypto_df: pd.DataFrame | None = None,
    permutations: int = 100,
    seed: int = 42,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect bivariate Hawkes cross-excitation (Media/Social -> Market/Crypto spikes) vs circular-shift null."""
    media_events = _extract_media_timestamps(media_df)
    spikes_by_entity = _extract_market_spikes(market_df, crypto_df)

    if len(media_events) < 3 or not spikes_by_entity:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    rows: list[dict[str, Any]] = []

    for eid, spike_times in spikes_by_entity.items():
        if len(spike_times) < 3:
            continue

        ent_info = entity_lookup.get(eid, {})
        ent_name = str(ent_info.get("name") or eid)
        ent_tokens = [tok for tok in ent_name.lower().split() if len(tok) > 3]

        matched_media = [
            ts for ts, txt in media_events
            if ent_name.lower() in txt or (ent_tokens and all(tok in txt for tok in ent_tokens[:2]))
        ]
        use_media = matched_media if len(matched_media) >= 3 else [ts for ts, _ in media_events]
        if len(use_media) < 3:
            continue

        all_ts = use_media + spike_times
        origin = min(all_ts)
        end_ts = max(all_ts)
        t_end = max(1.0, (end_ts - origin).total_seconds() / 3600.0 + 1.0)

        t0_hours = sorted((ts - origin).total_seconds() / 3600.0 for ts in use_media)
        t1_hours = sorted((ts - origin).total_seconds() / 3600.0 for ts in spike_times)

        fit = _fit_bivariate_hawkes_mle(t0_hours, t1_hours, t_end)
        alpha_10 = fit["alpha_10"]
        alpha_11 = fit["alpha_11"]
        beta = fit["beta"]

        # Reverse direction (Market -> Media) for directional asymmetry check
        fit_rev = _fit_bivariate_hawkes_mle(t1_hours, t0_hours, t_end)
        alpha_01 = fit_rev["alpha_10"]

        null_run = _circular_shift_hawkes_null(
            observed_alpha10=alpha_10,
            t0_hours=t0_hours,
            t1_hours=t1_hours,
            t_end=t_end,
            beta=beta,
            iterations=permutations,
            seed=seed,
        )

        causal_ratio = round(alpha_10 / max(1e-4, alpha_10 + alpha_11), 4)
        rows.append(
            {
                "entity_id": eid,
                "entity_name": ent_name,
                "media_event_count": len(t0_hours),
                "market_spike_count": len(t1_hours),
                "alpha_media_to_market": round(alpha_10, 4),
                "alpha_market_self": round(alpha_11, 4),
                "alpha_market_to_media": round(alpha_01, 4),
                "decay_beta_per_hour": round(beta, 4),
                "directional_causal_share": causal_ratio,
                "null_mean_alpha": null_run.null_mean,
                "p_value": null_run.p_value,
            }
        )

        if alpha_10 >= 0.15 and null_run.p_value <= 0.10:
            score = min(1.0, round(max(0.5, 1.0 - null_run.p_value) * min(1.0, alpha_10 / 0.5), 4))
            alerts.append(
                Alert(
                    pattern_code="T_HAWKES",
                    hypothesis_id="H_CMTHF_HAWKES",
                    title=f"Hawkes media-to-market cross-excitation for {ent_name} (alpha={alpha_10:.2f})",
                    summary=(
                        f"Bivariate Hawkes MLE estimates Media->Market branching ratio alpha_10={alpha_10:.3f} "
                        f"(vs self-excitation alpha_11={alpha_11:.3f}, decay beta={beta:.2f}/hr) across "
                        f"{len(t0_hours)} media events and {len(t1_hours)} market/crypto spikes; "
                        f"circular-shift null mean={null_run.null_mean:.3f} (p={null_run.p_value:.4f})."
                    ),
                    entity_ids=[eid] if eid in entity_lookup else [],
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    score=score,
                    p_value=null_run.p_value,
                    null_model=null_run,
                    legal_relevance=(
                        "Temporal lead-lag excitation indicator consistent with coordinated hype, "
                        "pump-and-dump, or information-leak trading."
                    ),
                    caveats=[
                        "Hawkes excitation measures temporal Granger-like precedence, not direct causation.",
                        "Scheduled earnings or macro announcements can drive simultaneous media and volume bursts.",
                    ],
                )
            )

    return alerts, pd.DataFrame(rows)
