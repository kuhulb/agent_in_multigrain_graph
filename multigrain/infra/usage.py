"""Multigrain infra usage."""

from __future__ import annotations

import json


TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
    "uncached_input_tokens",
    "reasoning_tokens",
)


def usage_for(db, owner=None, *, capability_only=False):
    sql = """SELECT status,usage,rejected,
                    json_extract(response, '$.choices[0].finish_reason') AS finish_reason,
                    json_type(response, '$.choices[0].message') AS message_type,
                    json_extract(response, '$.choices[0].message.content') AS content,
                    json_type(response, '$.choices[0].message.content') AS content_type
             FROM requests WHERE status <> 'prepared'"""
    if capability_only:
        rows = db.execute(sql + " AND owner LIKE 'capability:%'").fetchall()
    elif owner is not None:
        rows = db.execute(sql + " AND owner=?", (owner,)).fetchall()
    else:
        rows = db.execute(sql).fetchall()
    sums = dict.fromkeys(TOKEN_FIELDS, 0)
    known = dict.fromkeys(TOKEN_FIELDS, 0)
    paired_input = paired_cache = cache_known = cache_positive = 0
    usage_missing = usage_invalid = 0
    rejected_attempts = rejected_total_known = rejected_total = 0
    content_observed = content_nonempty = content_chars = content_tokens_known = content_tokens = 0
    max_output = None
    for row in rows:
        u = json.loads(row["usage"]) if row["usage"] else {}
        # Earlier databases did not normalize total/reasoning and could drop partial token data.
        if u and "total_tokens" not in u:
            legacy = normalize_usage(u.get("raw"))
            legacy.update({k: u[k] for k in TOKEN_FIELDS if u.get(k) is not None})
            if legacy["total_tokens"] is None and all(
                legacy[k] is not None for k in ("input_tokens", "output_tokens")
            ):
                legacy["total_tokens"] = legacy["input_tokens"] + legacy["output_tokens"]
            u = legacy
        content_observed += row["message_type"] == "object"
        if row["content_type"] == "text" and row["content"]:
            content_nonempty += 1
            content_chars += len(row["content"])
            raw_usage = u.get("raw")
            if not isinstance(raw_usage, dict):
                raw_usage = {}
            details = raw_usage.get("completion_tokens_details")
            plain_tokens = details.get("content_tokens") if isinstance(details, dict) else None
            if plain_tokens is None:
                plain_tokens = raw_usage.get("content_tokens")
            if (
                type(plain_tokens) is int and plain_tokens >= 0
                and (u.get("output_tokens") is None or plain_tokens <= u["output_tokens"])
            ):
                content_tokens_known += 1
                content_tokens += plain_tokens
        usage_missing += not any(u.get(k) is not None for k in TOKEN_FIELDS)
        usage_invalid += bool(u.get("issues"))
        if row["rejected"]:
            rejected_attempts += 1
            if u.get("total_tokens") is not None:
                rejected_total_known += 1
                rejected_total += u["total_tokens"]
        if u.get("input_tokens") is not None and u.get("cached_input_tokens") is not None:
            paired_input += u["input_tokens"]
            paired_cache += u["cached_input_tokens"]
            cache_known += 1
            cache_positive += u["cached_input_tokens"] > 0
        for k in TOKEN_FIELDS:
            if u.get(k) is not None:
                sums[k] += u[k]
                known[k] += 1
        if u.get("output_tokens") is not None:
            max_output = max(max_output or 0, u["output_tokens"])
    return {
        **{k: sums[k] if known[k] else None for k in TOKEN_FIELDS},
        "attempts": len(rows),
        "known_counts": known,
        "complete": {k: bool(rows) and known[k] == len(rows) for k in TOKEN_FIELDS},
        "outcome_unknown": sum(r["status"] in {"outcome_unknown", "sent"} for r in rows),
        "pending_requests": sum(r["status"] == "sent" for r in rows),
        "usage_missing_requests": usage_missing,
        "usage_invalid_requests": usage_invalid,
        "rejected_attempts": rejected_attempts,
        "rejected_total_tokens_known_requests": rejected_total_known,
        "known_rejected_total_tokens": rejected_total
        if rejected_total_known or not rejected_attempts else None,
        "finish_reason_known_requests": sum(r["finish_reason"] is not None for r in rows),
        "finish_length_requests": sum(r["finish_reason"] == "length" for r in rows),
        "content_observed_requests": content_observed,
        "content_nonempty_requests": content_nonempty,
        "content_nonempty_ratio": content_nonempty / content_observed if content_observed else None,
        "content_chars": content_chars,
        "content_tokens_known_requests": content_tokens_known,
        "known_content_tokens": content_tokens if content_tokens_known else None,
        "max_output_tokens": max_output,
        "cache_pair_input_tokens": paired_input,
        "cache_pair_cached_tokens": paired_cache,
        "cache_known_requests": cache_known,
        "cache_positive_requests": cache_positive,
    }


def normalize_usage(raw):
    issues = []

    def fields(value, name):
        if isinstance(value, dict):
            return value
        if value is not None:
            issues.append(f"Invalid usage object: {name}")
        return {}

    def count(obj, key):
        value = obj.get(key)
        if value is None or (type(value) is int and value >= 0):
            return value
        issues.append(f"Invalid token count: {key}")
        return None

    def first(*values):
        return next((v for v in values if v is not None), None)

    u = fields(raw, "usage")
    prompt = fields(u.get("prompt_tokens_details"), "prompt_tokens_details")
    completion = fields(u.get("completion_tokens_details"), "completion_tokens_details")
    i = first(count(u, "prompt_tokens"), count(u, "input_tokens"))
    o = first(count(u, "completion_tokens"), count(u, "output_tokens"))
    total = count(u, "total_tokens")
    cache = count(prompt, "cached_tokens")
    hit = count(u, "prompt_cache_hit_tokens")
    miss = count(u, "prompt_cache_miss_tokens")
    reasoning = first(count(completion, "reasoning_tokens"), count(u, "reasoning_tokens"))
    if total is not None and any(t is not None and t > total for t in (i, o)):
        issues.append("Total tokens less than a reported component")
        total = None
    if i is not None and o is not None:
        if total is not None and total != i + o:
            issues.append("Total tokens inconsistent with reported input and output")
        total = i + o
    if cache is not None and hit is not None and cache != hit:
        issues.append("Conflicting provider cache-hit counts")
        cache = None
    else:
        cache = first(cache, hit)
    if i is None and cache is not None and miss is not None:
        i = cache + miss
        if total is not None and (i > total or (o is not None and i + o != total)):
            issues.append("Cache-derived input tokens inconsistent with total")
            i = None
        elif total is None and o is not None:
            total = i + o
    if i is not None:
        if cache is not None and cache > i:
            issues.append("Cache-hit tokens exceed input tokens")
            cache = None
        if miss is not None and miss > i:
            issues.append("Cache-miss tokens exceed input tokens")
            miss = None
        if cache is not None and miss is not None and cache + miss != i:
            issues.append("Cache-hit and cache-miss tokens do not sum to input tokens")
            cache = miss = None
        elif cache is not None:
            miss = i - cache
        elif miss is not None:
            cache = i - miss
    if o is not None and reasoning is not None and reasoning > o:
        issues.append("Reasoning tokens exceed output tokens")
        reasoning = None
    return {
        "input_tokens": i,
        "output_tokens": o,
        "total_tokens": total,
        "cached_input_tokens": cache,
        "uncached_input_tokens": miss,
        "reasoning_tokens": reasoning,
        "raw": raw,
        "issues": issues,
    }
