"""Multigrain infra files."""

from __future__ import annotations

from pathlib import Path
import contextlib
import hashlib
import json
import os
import uuid


_SECRET_VALUES = set()


def redact(value):
    if isinstance(value, dict):
        return {
            k: (
                "<redacted>" if k.endswith("API_KEY") or k.lower() == "authorization" else redact(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(x) for x in value]
    if isinstance(value, tuple):
        return [redact(x) for x in value]
    if isinstance(value, str):
        for token in sorted(_SECRET_VALUES, key=len, reverse=True):
            if token:
                value = value.replace(token, "<redacted>")
    return value


def dumps(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def ordered_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def reason_issue(args):
    if "reason" not in args:
        return "missing"
    reason = args["reason"]
    if not isinstance(reason, str):
        return "type"
    if not reason.strip():
        return "empty"
    return "long" if len(reason) > 1000 else None


def digest(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def atomic_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with open(temp, "wb") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def atomic_bytes(path, content):
    with atomic_file(path) as stream:
        stream.write(content)


def write_json(path, value):
    atomic_bytes(path, (dumps(value) + "\n").encode())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    with atomic_file(path) as stream:
        for row in rows:
            stream.write(dumps(row).encode("utf-8") + b"\n")
