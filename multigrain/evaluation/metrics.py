"""Multigrain evaluation metrics."""

from __future__ import annotations

from multigrain.infra.usage import TOKEN_FIELDS


def token_summary(usages):
    totals = {}
    for field in TOKEN_FIELDS:
        values = [u[field] for u in usages if u.get(field) is not None]
        complete = [
            u[field] for u in usages if u.get("complete", {}).get(field) and u.get(field) is not None
        ]
        totals["known_" + field] = sum(values) if values else None
        totals[field + "_known_requests"] = sum(
            u.get("known_counts", {}).get(field, 0) for u in usages
        )
        totals[field + "_complete_n"] = len(complete)
        totals[field + "_complete_mean"] = sum(complete) / len(complete) if complete else None
    for field in (
        "outcome_unknown",
        "pending_requests",
        "usage_missing_requests",
        "usage_invalid_requests",
        "rejected_attempts",
        "rejected_total_tokens_known_requests",
        "finish_reason_known_requests",
        "finish_length_requests",
        "content_observed_requests",
        "content_nonempty_requests",
        "content_chars",
        "content_tokens_known_requests",
        "cache_pair_input_tokens",
        "cache_pair_cached_tokens",
        "cache_known_requests",
        "cache_positive_requests",
    ):
        totals[field] = sum(u.get(field, 0) for u in usages)
    attempts = sum(u.get("attempts", 0) for u in usages)
    paired_input = totals["cache_pair_input_tokens"]
    paired_cache = totals["cache_pair_cached_tokens"]
    cache_known = totals["cache_known_requests"]
    rejected_totals = [
        u["known_rejected_total_tokens"] for u in usages
        if u.get("known_rejected_total_tokens") is not None and u.get("rejected_attempts")
    ]
    content_token_counts = [u["known_content_tokens"] for u in usages if u.get("known_content_tokens") is not None]
    totals.update(
        request_attempts=attempts,
        input_usage_complete_n=totals["input_tokens_complete_n"],
        known_rejected_total_tokens=sum(rejected_totals)
        if rejected_totals else None if totals["rejected_attempts"] else 0,
        max_output_tokens=max(
            (u["max_output_tokens"] for u in usages if u.get("max_output_tokens") is not None),
            default=None,
        ),
        content_nonempty_ratio=totals["content_nonempty_requests"] / totals["content_observed_requests"]
        if totals["content_observed_requests"] else None,
        known_content_tokens=sum(content_token_counts) if content_token_counts else None,
        cache_pair_uncached_tokens=paired_input - paired_cache,
        cache_coverage=cache_known / attempts if attempts else None,
        cache_token_ratio=paired_cache / paired_input if paired_input else None,
        cache_hit_request_ratio=totals["cache_positive_requests"] / cache_known
        if cache_known else None,
    )
    return totals


def metrics(rows, truth, classes):
    if not rows:
        return {"n": 0, "accuracy": None, "macro_f1": None}
    correct = sum(
        r["status"] == "submitted" and r["prediction"] == truth[r["target_id"]] for r in rows
    )
    f1 = []
    for label in classes:
        tp = fp = fn = 0
        for row in rows:
            actual = truth[row["target_id"]]
            pred = row["prediction"] if row["status"] == "submitted" else object()
            tp += actual == label and pred == label
            fp += actual != label and pred == label
            fn += actual == label and pred != label
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
    return {"n": len(rows), "accuracy": correct / len(rows), "macro_f1": sum(f1) / len(f1)}
