"""Multigrain graph embeddings."""

from __future__ import annotations

import io

from multigrain.graph.dataset import fine_text
from multigrain.infra.config import config_path, integer
from multigrain.infra.errors import RetryLater
from multigrain.infra.files import atomic_bytes, digest, file_hash, write_json
from multigrain.version import VERSION


def chunk_ranges(length, width, overlap):
    if not 0 <= overlap < width:
        raise ValueError("Invalid embedding overlap/window")
    end_before = 0
    for start in range(0, length, width - overlap):
        end = min(start + width, length)
        yield start, end, end - max(start, end_before)
        end_before = end
        if end == length:
            break


def encode_artifacts(raw, coarse, c, folder, store):
    import numpy as np
    from FlagEmbedding import BGEM3FlagModel

    model_path = config_path(c, "EMBED_MODEL_PATH")
    model = None
    texts = {
        "fine": [fine_text(p) for p in raw["papers"]],
        "coarse": [
            r["summary"] + "\nKeywords: " + ", ".join(r["keywords"]) for r in coarse["communities"]
        ],
    }
    meta = {
        "schema_version": VERSION,
        "model_revision": c["EMBED_MODEL_REVISION"],
        "model_path": str(model_path),
        "text_hashes": {k: digest(v) for k, v in texts.items()},
        "chunk_version": "embedding_chunk_v1",
        "files": [],
    }
    for kind, values in texts.items():
        chunk_rows = integer(c, "EMBED_CHUNK_ROWS", 64, 1)
        for start in range(0, len(values), chunk_rows):
            end = min(start + chunk_rows, len(values))
            key = f"vector:{kind}:{start}:{end}"
            saved = store.artifact(key)
            target = folder / "embeddings" / f"{kind}_{start}_{end}.npy"
            if saved and target.exists() and file_hash(target) == saved["sha256"]:
                meta["files"].append(saved)
                continue
            if model is None:
                model = BGEM3FlagModel(str(model_path), use_fp16=True, devices="cuda:0")
                # The official encode() normally performs this preparation; direct
                # token-ID batches use its official dense forward path after the same setup.
                model.model.half().to("cuda:0").eval()
            vectors, detail = [], []
            max_tokens = integer(c, "EMBED_MAX_INPUT_TOKENS", 8192, 8)
            special = model.tokenizer.num_special_tokens_to_add(pair=False)
            jobs = []
            for node, text in enumerate(values[start:end], start):
                token_ids = model.tokenizer.encode(text, add_special_tokens=False)
                blocks = list(
                    chunk_ranges(
                        len(token_ids),
                        max_tokens - special,
                        integer(c, "EMBED_OVERLAP_TOKENS", 128),
                    )
                )
                for a, b, weight in blocks:
                    ids = model.tokenizer.build_inputs_with_special_tokens(token_ids[a:b])
                    jobs.append((node, weight, ids))
                detail.append(
                    {
                        "id": node,
                        "tokens": len(token_ids),
                        "blocks": blocks,
                        "special_tokens": special,
                    }
                )
            import torch

            sums = {}
            weights = {}
            batch = integer(c, "EMBED_BATCH_SIZE", 16, 1)
            cursor = 0
            while cursor < len(jobs):
                group = jobs[cursor : cursor + batch]
                try:
                    inputs = model.tokenizer.pad(
                        [
                            {"input_ids": ids, "attention_mask": [1] * len(ids)}
                            for _, _, ids in group
                        ],
                        padding=True,
                        return_tensors="pt",
                    ).to("cuda:0")
                    with torch.inference_mode():
                        dense = (
                            model.model(
                                inputs,
                                return_dense=True,
                                return_sparse=False,
                                return_colbert_vecs=False,
                            )["dense_vecs"]
                            .float()
                            .cpu()
                            .numpy()
                        )
                    for (node, weight, _), vector in zip(group, dense):
                        norm = np.linalg.norm(vector)
                        if not np.isfinite(vector).all() or norm == 0:
                            raise ValueError("Invalid dense vector")
                        value = vector / norm * weight
                        sums[node] = sums.get(node, 0) + value
                        weights[node] = weights.get(node, 0) + weight
                    cursor += len(group)
                except torch.cuda.OutOfMemoryError:
                    store.failure(
                        owner=key,
                        code="EMBEDDING_OOM",
                        batch_size=batch,
                        cursor=cursor,
                        exposed=False,
                    )
                    torch.cuda.empty_cache()
                    if batch == 1:
                        raise RetryLater(
                            "Embedding OOM at minimum batch; resume after resources are free"
                        )
                    batch = max(1, batch // 2)
            for node in range(start, end):
                vector = sums[node] / weights[node]
                vector = vector / np.linalg.norm(vector)
                if not np.isfinite(vector).all():
                    raise ValueError("Invalid embedding")
                vectors.append(vector.astype("float32"))
            array = np.stack(vectors)
            buffer = io.BytesIO()
            np.save(buffer, array, allow_pickle=False)
            atomic_bytes(target, buffer.getvalue())
            record = {
                "kind": kind,
                "start": start,
                "end": end,
                "path": str(target.relative_to(folder)),
                "shape": list(array.shape),
                "sha256": file_hash(target),
            }
            write_json(folder / "embeddings" / f"{kind}_{start}_{end}.details.json", detail)
            store.save_artifact(key, record)
            meta["files"].append(record)
            print("EMBEDDING", kind, end, "/", len(values), flush=True)
    write_json(folder / "embeddings/embedding_meta.json", meta)
    return meta
