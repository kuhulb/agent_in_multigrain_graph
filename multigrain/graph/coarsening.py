"""Multigrain graph coarsening."""

from __future__ import annotations

from collections import Counter

from multigrain.version import VERSION


def make_coarse(raw, partition, dataset):
    members = [r["members"] for r in partition["communities"]]
    flat = [n for group in members for n in group]
    if sorted(flat) != list(range(len(raw["paper_ids"]))):
        raise ValueError("Partition does not cover every fine node exactly once")
    mapping = [None] * len(flat)
    for c, group in enumerate(members):
        if not group or group != sorted(group):
            raise ValueError("Empty/unsorted community")
        for n in group:
            mapping[n] = c
    internal = Counter()
    cross = Counter()
    for a, b in raw["fine_edges"]:
        ca, cb = mapping[a], mapping[b]
        if ca == cb:
            internal[ca] += 1
        else:
            cross[tuple(sorted((ca, cb)))] += 1
    m = len(raw["fine_edges"])
    communities, qs = [], []
    for c, group in enumerate(members):
        n, e = len(group), internal[c]
        d = sum(len(raw["fine_adj"][i]) for i in group)
        q = e / m - (d / (2 * m)) ** 2 if m else 0.0
        qs.append(q)
        stats = {
            "density": 2 * e / (n * (n - 1)) if n > 1 else 0.0,
            "avg_internal_degree": 2 * e / n,
            "ext_deg_frac": (d - 2 * e) / d if d else 0.0,
            "q_raw": q,
            "level": partition["communities"][c]["original_stats"]["level"],
        }
        communities.append(
            {
                "id": c,
                "size": n,
                "stats": stats,
                "original_stats": partition["communities"][c]["original_stats"],
            }
        )
    lo, hi = min(qs), max(qs)
    for c, q in zip(communities, qs):
        c["stats"]["q_norm"] = (q - lo) / (hi - lo) if hi != lo else 0.0
    assert sum(internal.values()) + sum(cross.values()) == m
    return {
        "schema_version": VERSION,
        "dataset": dataset,
        "graph_sha256": raw["graph_sha256"],
        "num_fine_nodes": len(flat),
        "node_to_coarse": mapping,
        "communities": communities,
        "coarse_edges": [{"u": a, "v": b, "weight": w} for (a, b), w in sorted(cross.items())],
        "louvain_source_sha256": partition["source_sha256"],
        "weight_convention": partition["weight_convention"],
    }
