"""Multigrain graph artifacts."""

from __future__ import annotations

from pathlib import Path

from multigrain.infra.files import digest, file_hash, read_json
from multigrain.version import VERSION


def load_search_data(folder):
    import numpy as np

    folder = Path(folder)
    manifest = read_json(folder / "build_manifest.json")
    if manifest.get("status") != "ready" or manifest.get("schema_version") != VERSION:
        raise ValueError(
            "A finished schema-v3 graph build is required; run build_coarse_graph.py separately"
        )
    for artifact in manifest["artifacts"]:
        p = (folder / artifact["path"]).resolve()
        if not p.is_relative_to(folder.resolve()) or file_hash(p) != artifact["sha256"]:
            raise ValueError(f"Artifact invalid: {artifact['path']}")
    raw = read_json(folder / "artifacts/raw_graph.json")
    coarse = read_json(folder / "artifacts/coarse_graph.json")
    if (
        coarse["graph_sha256"] != raw["graph_sha256"]
        or manifest["source_graph_sha256"] != raw["graph_sha256"]
    ):
        raise ValueError("Graph identity mismatch")
    n = len(raw["papers"])
    k = len(coarse["communities"])
    if len(coarse["node_to_coarse"]) != n or any(
        type(x) is not int or not 0 <= x < k for x in coarse["node_to_coarse"]
    ):
        raise ValueError("Invalid coarse mapping")
    coarse_adj = [{} for _ in range(k)]
    for e in coarse["coarse_edges"]:
        coarse_adj[e["u"]][e["v"]] = e["weight"]
        coarse_adj[e["v"]][e["u"]] = e["weight"]
    members = [[] for _ in range(k)]
    for node, community in enumerate(coarse["node_to_coarse"]):
        members[community].append(node)
    meta = read_json(folder / "embeddings/embedding_meta.json")
    expected_revision = manifest.get("model_settings", {}).get("embedding_revision")
    if expected_revision and meta.get("model_revision") != expected_revision:
        raise ValueError("Embedding model revision does not match the graph manifest")
    vectors = {}
    for kind, count in [("fine", n), ("coarse", k)]:
        parts = sorted([x for x in meta["files"] if x["kind"] == kind], key=lambda x: x["start"])
        cursor = 0
        arrays = []
        for part in parts:
            if part["start"] != cursor:
                raise ValueError("Noncontiguous embedding rows")
            arr = np.load(folder / part["path"], allow_pickle=False)
            if (
                arr.ndim != 2 or arr.shape[1] == 0 or arr.shape[0] != part["end"] - cursor
                or list(arr.shape) != part["shape"] or not np.issubdtype(arr.dtype, np.floating)
                or not np.isfinite(arr).all()
            ):
                raise ValueError(f"Invalid {kind} vector block")
            arrays.append(arr)
            cursor = part["end"]
        if cursor != count or not arrays:
            raise ValueError(f"Incomplete {kind} vectors")
        vectors[kind] = np.concatenate(arrays)
        if not np.allclose(np.linalg.norm(vectors[kind], axis=1), 1, atol=1e-4):
            raise ValueError(f"Unnormalized {kind} vectors (including zero-norm rows)")
    if vectors["fine"].shape[1] != vectors["coarse"].shape[1]:
        raise ValueError("Fine and coarse embedding dimensions do not match")
    from multigrain.graph.dataset import fine_text

    return {
        "raw": raw,
        "coarse": coarse,
        "manifest": manifest,
        "manifest_hash": digest(manifest),
        "fine_adj": raw["fine_adj"],
        "coarse_adj": coarse_adj,
        "members": members,
        "fine_texts": [fine_text(p) for p in raw["papers"]],
        "coarse_texts": [
            x["summary"] + "\nKeywords: " + ", ".join(x["keywords"]) for x in coarse["communities"]
        ],
        "vectors": vectors,
        "mapping": coarse["node_to_coarse"],
    }
