"""Reusable null models and Benjamini-Hochberg FDR multiple-testing control."""

from __future__ import annotations

import random
from typing import Iterable

import networkx as nx
import numpy as np

from fin_investigator.models.schemas import NullModelRun


def benjamini_hochberg(p_values: Iterable[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    p_list = list(p_values)
    m = len(p_list)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_list), key=lambda x: x[1])
    adjusted = [1.0] * m
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_idx]
        rank = rank_idx + 1
        q = min(prev, (p * m) / rank)
        q = min(1.0, max(0.0, q))
        adjusted[orig_idx] = q
        prev = q
    return adjusted


def degree_preserving_rewire_betweenness(
    graph: nx.Graph,
    observed_betweenness: dict[str, float],
    target_nodes: list[str],
    iterations: int = 100,
    seed: int = 42,
) -> dict[str, NullModelRun]:
    """Compare observed betweenness centrality against degree-preserving rewired graphs."""
    rng = random.Random(seed)
    null_samples: dict[str, list[float]] = {n: [] for n in target_nodes}
    n_edges = graph.number_of_edges()

    if n_edges < 4 or graph.number_of_nodes() < 4:
        return {
            n: NullModelRun(
                null_model_type="degree_preserving_rewiring",
                iterations=0,
                seed=seed,
                observed_statistic=observed_betweenness.get(n, 0.0),
                null_mean=observed_betweenness.get(n, 0.0),
                null_std=0.0,
                percentile=50.0,
                p_value=1.0,
            )
            for n in target_nodes
        }

    nswap = max(n_edges * 2, 10)
    for it in range(iterations):
        g_rand = graph.copy()
        try:
            nx.double_edge_swap(g_rand, nswap=nswap, max_tries=nswap * 10, seed=rng.randint(0, 10**9))
        except (nx.NetworkXError, nx.NetworkXAlgorithmError):
            pass
        bc = nx.betweenness_centrality(g_rand, normalized=True)
        for n in target_nodes:
            null_samples[n].append(bc.get(n, 0.0))

    results: dict[str, NullModelRun] = {}
    for n in target_nodes:
        obs = observed_betweenness.get(n, 0.0)
        arr = np.array(null_samples[n], dtype=float)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        pct = float(np.mean(arr <= obs) * 100.0)
        p_val = float((1 + np.sum(arr >= obs)) / (1 + len(arr)))
        results[n] = NullModelRun(
            null_model_type="degree_preserving_rewiring",
            iterations=iterations,
            seed=seed,
            observed_statistic=round(obs, 6),
            null_mean=round(mean, 6),
            null_std=round(std, 6),
            percentile=round(pct, 2),
            p_value=round(p_val, 6),
        )
    return results


def circular_time_shift_null(
    observed_count: float,
    anchor_days: list[int],
    follow_days: list[int],
    span_days: int,
    window_days: int,
    iterations: int = 200,
    seed: int = 42,
) -> NullModelRun:
    """Circularly shift follow-up event timestamps to break cross-stream alignment."""
    rng = random.Random(seed)
    if span_days <= 0 or not anchor_days or not follow_days:
        return NullModelRun(
            null_model_type="circular_time_shift",
            iterations=0,
            seed=seed,
            observed_statistic=observed_count,
            null_mean=0.0,
            null_std=0.0,
            percentile=50.0,
            p_value=1.0,
        )

    counts: list[float] = []
    for _ in range(iterations):
        shift = rng.randint(1, max(1, span_days - 1))
        shifted = [(d + shift) % span_days for d in follow_days]
        c = 0
        for a in anchor_days:
            for f in shifted:
                delta = f - a
                if 0 <= delta <= window_days:
                    c += 1
        counts.append(float(c))

    arr = np.array(counts, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    pct = float(np.mean(arr <= observed_count) * 100.0)
    p_val = float((1 + np.sum(arr >= observed_count)) / (1 + len(arr)))
    return NullModelRun(
        null_model_type="circular_time_shift",
        iterations=iterations,
        seed=seed,
        observed_statistic=observed_count,
        null_mean=round(mean, 4),
        null_std=round(std, 4),
        percentile=round(pct, 2),
        p_value=round(p_val, 6),
    )
