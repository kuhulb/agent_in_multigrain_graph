"""Multigrain graph dataset."""

from __future__ import annotations

from pathlib import Path
import csv

from multigrain.infra.files import digest


def fine_text(paper):
    return f"Title: {paper['title']}\nAbstract: {paper['abstract']}"


def load_raw_graph(folder):
    folder = Path(folder)
    papers = []
    for line in (folder / "papers.jsonl").read_text().splitlines():
        r = __import__("json").loads(line)
        if not isinstance(r.get("paper_id"), str) or not r["paper_id"]:
            raise ValueError("paper_id must be a nonempty string")
        for field in ("title", "abstract"):
            if not isinstance(r.get(field), str):
                raise ValueError(f"{field} must be a string")
            r[field] = r[field].replace("\r\n", "\n").replace("\r", "\n").strip()
        papers.append({k: r[k] for k in ("paper_id", "title", "abstract")})
    papers.sort(key=lambda r: r["paper_id"])
    ids = [r.pop("paper_id") for r in papers]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Duplicate or empty paper collection")
    lookup = {x: i for i, x in enumerate(ids)}
    edges = set()
    with open(folder / "citations.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            a, b = lookup[r["source_id"]], lookup[r["target_id"]]
            if a != b:
                edges.add(tuple(sorted((a, b))))
    edges = [list(e) for e in sorted(edges)]
    adj = [[] for _ in ids]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    adj = [sorted(x) for x in adj]
    identity = {"papers": papers, "paper_ids": ids, "fine_edges": edges}
    return dict(identity, paper_id_to_fine=lookup, fine_adj=adj, graph_sha256=digest(identity))
