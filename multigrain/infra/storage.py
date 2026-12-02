"""Multigrain infra storage."""

from __future__ import annotations

from pathlib import Path
import contextlib
import json
import sqlite3
import time
import uuid

from multigrain.infra.files import dumps, ordered_json, reason_issue, redact, write_jsonl
from multigrain.infra.timing import phase, timed
from multigrain.infra.usage import TOKEN_FIELDS, usage_for


class Store:
    def __init__(self, path, initialize=True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        if initialize:
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        if initialize:
            self.db.executescript("""
          CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS tasks(key TEXT PRIMARY KEY,status TEXT NOT NULL,data TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY,owner TEXT NOT NULL,step INTEGER NOT NULL,
            generation INTEGER NOT NULL,status TEXT NOT NULL,payload TEXT NOT NULL,response TEXT,usage TEXT,
            error TEXT,latency REAL,rejected INTEGER NOT NULL DEFAULT 0,
            recovery_index INTEGER NOT NULL DEFAULT 0, transport_index INTEGER NOT NULL DEFAULT 0);
          CREATE INDEX IF NOT EXISTS request_lookup ON requests(owner,step,generation);
          CREATE TABLE IF NOT EXISTS events(key TEXT PRIMARY KEY,data TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS failures(id TEXT PRIMARY KEY,data TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS artifacts(key TEXT PRIMARY KEY,data TEXT NOT NULL);
        """)
            self.db.commit()
        self.request_metadata = any(
            r["name"] == "recovery_index" for r in self.db.execute("PRAGMA table_info(requests)")
        )

    @contextlib.contextmanager
    def tx(self):
        with phase("storage_seconds"), self.db:
            # Acquire the write lock before checking state, avoiding WAL read-to-write races.
            self.db.execute("BEGIN IMMEDIATE")
            yield self.db
            n = int(self.meta("commit_seq", 0)) + 1
            self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("commit_seq", dumps(n)))

    @timed("storage_seconds")
    def meta(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key, value):
        with self.tx() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, dumps(value)))

    def pin(self, key, value):
        old = self.meta(key)
        if old is not None and old != value:
            raise ValueError(f"Identity conflict for {key}; use a new stage ID")
        if old is None:
            self.set_meta(key, value)

    @timed("storage_seconds")
    def task(self, key):
        row = self.db.execute("SELECT data FROM tasks WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def save_task(self, key, value):
        serialize = ordered_json if self.meta("agent_protocol") is not None else dumps
        with self.tx() as db:
            db.execute(
                "INSERT OR REPLACE INTO tasks VALUES(?,?,?)", (key, value["status"], serialize(value))
            )

    @timed("storage_seconds")
    def task_statuses(self):
        return dict(self.db.execute("SELECT key,status FROM tasks ORDER BY rowid"))

    @timed("storage_seconds")
    def artifact(self, key):
        r = self.db.execute("SELECT data FROM artifacts WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else None

    def save_artifact(self, key, value):
        with self.tx() as db:
            db.execute("INSERT OR REPLACE INTO artifacts VALUES(?,?)", (key, dumps(value)))

    def enable_timing(self):
        with self.tx() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS timing(
                    kind TEXT NOT NULL, id TEXT NOT NULL, owner TEXT, data TEXT NOT NULL,
                    PRIMARY KEY(kind,id))"""
            )
            db.execute("CREATE INDEX IF NOT EXISTS timing_owner ON timing(kind, owner)")

    def save_timing(self, kind, record_id, owner, record):
        with self.tx() as db:
            db.execute(
                "INSERT OR REPLACE INTO timing(kind,id,owner,data) VALUES(?,?,?,?)",
                (kind, record_id, owner, dumps(record)),
            )

    def export_timing(self, folder):
        records = self.db.execute(
            "SELECT kind,id,owner,data FROM timing ORDER BY rowid"
        )
        write_jsonl(Path(folder) / "timing.jsonl", (
            {"kind": row["kind"], "id": row["id"], "owner": row["owner"], **json.loads(row["data"])}
            for row in records
        ))

    def failure(self, **data):
        key = uuid.uuid4().hex
        data.update(failure_id=key, time=time.time())
        data = redact(data)
        with self.tx() as db:
            db.execute("INSERT INTO failures VALUES(?,?)", (key, dumps(data)))
        return key

    def commit_step(self, key, task, event, *, rejection=None, failure=None):
        serialize = ordered_json if self.meta("agent_protocol") is not None else dumps
        with self.tx() as db:
            if event is not None:
                operation = f"{key}:{event['step_id']}"
                if db.execute("SELECT 1 FROM events WHERE key=?", (operation,)).fetchone():
                    return False
                db.execute("INSERT INTO events VALUES(?,?)", (operation, dumps(event)))
            if rejection is not None:
                request_id, failure = rejection
                db.execute("UPDATE requests SET rejected=1 WHERE id=?", (request_id,))
            if failure is not None:
                failure_id = uuid.uuid4().hex
                failure = redact(dict(failure, failure_id=failure_id, time=time.time()))
                db.execute("INSERT INTO failures VALUES(?,?)", (failure_id, dumps(failure)))
            db.execute(
                "INSERT OR REPLACE INTO tasks VALUES(?,?,?)", (key, task["status"], serialize(task))
            )
        return True

    def recover_sent(self):
        rows = self.db.execute(
            "SELECT id,owner,step,generation FROM requests WHERE status='sent'"
        ).fetchall()
        for r in rows:
            with self.tx() as db:
                db.execute(
                    "UPDATE requests SET status='outcome_unknown',error=? WHERE id=?",
                    ("Interrupted before response persisted", r["id"]),
                )
            self.failure(
                owner=r["owner"],
                step_id=r["step"],
                generation_index=r["generation"],
                attempt_id=r["id"],
                code="OUTCOME_UNKNOWN",
                exposed=False,
            )

    def export(self, folder):
        folder = Path(folder)
        ordered_requests = self.meta("agent_protocol") is not None

        def request_rows():
            for row in self.db.execute("SELECT * FROM requests ORDER BY rowid"):
                entry = dict(row)
                for key in ("payload", "response", "usage"):
                    entry[key] = json.loads(entry[key]) if entry[key] else None
                if ordered_requests and entry["payload"] is not None:
                    entry["payload_ordered_json"] = row["payload"]
                if "transport_index" in entry:
                    entry["request_type"] = (
                        "transport_retry" if entry["transport_index"]
                        else "protocol_repair" if entry["generation"] else "decision"
                    )
                    if entry["owner"].startswith("capability:"):
                        entry["request_type"] = "capability_" + entry["request_type"]
                entry["usage_missing"] = not any(
                    (entry["usage"] or {}).get(key) is not None for key in TOKEN_FIELDS
                )
                yield entry

        write_jsonl(folder / "requests.jsonl", request_rows())
        for table, name in (("failures", "failures.jsonl"), ("events", "trajectory.jsonl")):
            rows = self.db.execute(f"SELECT data FROM {table} ORDER BY rowid")
            write_jsonl(folder / name, (json.loads(row["data"]) for row in rows))
        write_jsonl(
            folder / "results.jsonl",
            (
                result_for_task(self.db, row["key"], json.loads(row["data"]))
                for row in self.db.execute("SELECT key,data FROM tasks ORDER BY rowid")
            ),
        )


def result_for_task(db, key, task, include_trace=True):
    result = dict(task, task_key=key, usage=usage_for(db, key))
    state = task.get("state", {})
    for field in (
        "messages",
        "coarse_checkpoint",
        "first_fine_request_round",
        "first_new_fine_round",
        "fine_access_reason",
        "coarse_evidence_delivered",
    ):
        if field in state:
            result[field] = state[field]
    counts = dict(state.get("counts", {}))
    rows = db.execute(
        """SELECT step,generation,rejected,latency,
                  json_extract(response,'$.choices[0].message.tool_calls') AS native_calls,
                  json_array_length(response,'$.choices[0].message.tool_calls') AS tool_calls
           FROM requests WHERE owner=? AND status <> 'prepared'""", (key,)
    ).fetchall()
    counts.update(
        request_attempts=len(rows),
        model_generations=len({(r["step"], r["generation"]) for r in rows}),
        rolled_back_generations=len({(r["step"], r["generation"]) for r in rows if r["rejected"]}),
        distinct_communities=len(state.get("opened_communities", [])),
        submit_calls=int(task["status"] == "submitted"),
        distinct_fine_centers=len(state.get("queried_centers", {}).get("fine", [])),
        distinct_coarse_centers=len(state.get("queried_centers", {}).get("coarse", [])),
    )
    if "sample_runs" in task or "invalid_queries" in counts:
        generations = {(r["step"], r["generation"]) for r in rows}
        coarse_centers = set(state.get("queried_centers", {}).get("coarse", []))
        counts.update(
            api_attempts=len(rows),
            api_retries=len(rows) - len(generations),
            repair_attempts=sum(generation > 0 for _, generation in generations),
            tool_calls=sum(r["tool_calls"] or 0 for r in rows),
            logical_queries=counts.get("graph_tool_calls", 0),
            sample_recoveries=max(0, task.get("sample_runs", 0) - 1),
            distinct_accessed_coarse_nodes=len(coarse_centers.union(state.get("opened_communities", []))),
            distinct_accessed_fine_nodes=counts["distinct_fine_centers"],
        )
        latencies = [r["latency"] for r in rows if r["latency"] is not None]
        result["reported_request_latency_seconds"] = sum(latencies) if latencies else None
    if "returned_relations" in counts:
        counts.update(reason_anomalies=0, reason_order_measured=0, reason_first=0)
        for row in rows:
            calls = json.loads(row["native_calls"]) if row["tool_calls"] else []
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                args = function.get("arguments") if isinstance(function, dict) else None
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (ValueError, RecursionError):
                        continue
                if isinstance(args, dict):
                    counts["reason_order_measured"] += 1
                    counts["reason_first"] += next(iter(args), None) == "reason"
                    counts["reason_anomalies"] += reason_issue(args) is not None
        result["first_action"] = state.get("first_action")
    protocol_row = db.execute("SELECT value FROM meta WHERE key='agent_protocol'").fetchone()
    if protocol_row and json.loads(protocol_row[0]) in ("multigrain-agent-v4.1", "multigrain-agent-v4.2", "multigrain-agent-v4.5", "multigrain-agent-v4.5.1", "multigrain-agent-v4.5.2"):
        protocol = {
            "accepted_standard_search_calls": 0, "accepted_compatible_search_calls": 0,
            "requested_subqueries_in_accepted_calls": 0, "pair_structure_errors": 0,
            "semantic_query_errors": 0, "queries_without_new_text": 0,
            "repeated_error_repairs": 0, "repeated_error_predict_only": 0,
            "unrecoverable_argument_errors": 0,
        }
        normalization_types = {}
        for row in db.execute("SELECT key,data FROM events WHERE key LIKE ?", (key + ":%",)):
            event = json.loads(row["data"])
            if row["key"].rsplit(":", 1)[0] != key:
                continue
            protocol["repeated_error_predict_only"] += event["event_status"] == "repeat_error_predict_only"
            for call, feedback in zip(event.get("calls", []), event.get("results", [])):
                if "normalized_arguments" not in call:
                    continue
                standard = call["standard_protocol"]
                protocol["accepted_standard_search_calls" if standard else "accepted_compatible_search_calls"] += 1
                protocol["requested_subqueries_in_accepted_calls"] += len(call["queries"])
                for tag in call["normalization_types"]:
                    normalization_types[tag] = normalization_types.get(tag, 0) + 1
                fresh = {entry["ref"] for entry in feedback.get("new_evidence", [])}
                for query_args, source in zip(call["queries"], feedback.get("by_source", [])):
                    protocol["pair_structure_errors"] += "_pair_error" in query_args
                    protocol["semantic_query_errors"] += (
                        "_pair_error" not in query_args and source["status"] in (
                            "invalid_center", "invalid_args", "mode_forbidden", "duplicate",
                            "initial_coarse_search_required",
                        )
                    )
                    protocol["queries_without_new_text"] += source["executed"] and not any(
                        item["ref"] in fresh for item in source["items"]
                    )
                    fresh.difference_update(item["ref"] for item in source["items"])
        for row in db.execute("SELECT data FROM failures"):
            failure = json.loads(row["data"])
            if failure.get("owner") == key and failure.get("code") == "REPEATED_INVALID_ACTION":
                protocol["repeated_error_repairs"] += failure.get("generation_index") == 0
            if failure.get("owner") == key and failure.get("code") in ("INVALID_SEARCH", "INVALID_ARGUMENT"):
                protocol["unrecoverable_argument_errors"] += 1
        result["protocol_statistics"] = dict(protocol, normalization_types=normalization_types)
        counts.update(protocol)
    result["counts"] = counts
    if task["status"] == "submitted" and "evidence_ids" in task and "first_seen_step" in state:
        refs = task["evidence_ids"]
        home = state.get("home_id")
        result["citations"] = {
            "target": f"F:{task['target_id']}" in refs,
            "initial_community": home is not None and f"C:{home}" in refs,
            "retrieved": any(state["first_seen_step"].get(r, 0) > 0 for r in refs),
        }
    if not include_trace:
        for field in ("state", "active", "messages"):
            result.pop(field, None)
    return result
