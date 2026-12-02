"""Multigrain agent loop."""

from __future__ import annotations

import copy
import errno
import sqlite3
import time
import traceback

from multigrain.agent.context import (
    context_input_limit,
    pack_tool_batch,
    prediction_only,
    sample_payload,
    tool_messages,
)
from multigrain.agent.prompts import RETRY_PROMPT, retry_prompt
from multigrain.agent.protocol import (
    CallError,
    arguments,
    assistant_message,
    prepare_search,
    tool_response,
    validate_prediction,
)
from multigrain.agent.state import remaining, request_tools
from multigrain.agent.tools import result_shell
from multigrain.infra.config import integer
from multigrain.infra.errors import ConfigFailure, ContextFailure, RetryLater
from multigrain.infra.files import ordered_json
from multigrain.infra.llm import request_model
from multigrain.infra.timing import timed
from multigrain.retrieval.ppr import RetrievalError
from multigrain.retrieval.ranking import Retrieval
from multigrain.retrieval.settings import RetrievalSettings


def invalid_signature(calls, results):
    """Only consecutive identical, nonstructural failures without executed queries form a loop."""
    errors = []
    for call, result in zip(calls, results, strict=True):
        rows = result.get("by_source", [])
        for query_args, row in zip(call.get("queries", []), rows, strict=True):
            if row["executed"] or row["status"] in ("exhausted", "context_limited", "empty", "partial", "ok"):
                return None
            if "_pair_error" in query_args:
                return None
            errors.append([call["name"], row["source"], query_args.get("k"), row["status"]])
    return ordered_json(errors) if errors else None


@timed("context_protocol_seconds")
def handle_round(store, key, task, data, c, classes, schemas, counter, *, retrieval=None):
    started = time.monotonic()
    if task.get("active") is None:
        start = copy.deepcopy(task["state"])
        start["counts"]["model_rounds"] += 1
        task["active"] = {"start": start, "generation": 0, "step": start["counts"]["model_rounds"]}
        store.save_task(key, task)
    active = task["active"]
    start = active["start"]
    step, generation = active["step"], active["generation"]
    tools, _ = request_tools(data, start, c, schemas, decision=True)
    messages = list(start["messages"])
    if generation:
        messages.append({"role": "user", "content": active.get("retry_prompt", RETRY_PROMPT)})

    def payload_for(tools):
        return sample_payload(c, start, tools, messages, generation=generation,
                              repeat=task["repeat_id"], decision=True)

    payload = payload_for(tools)
    limit = context_input_limit(c)
    if counter(messages, tools, payload=payload) > limit:
        tools = prediction_only(schemas)
        payload = payload_for(tools)
        if counter(messages, tools, payload=payload) > limit:
            task.update(status="context_failure", failure_code="INPUT_TOO_LARGE", state=start, active=None)
            task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - started
            store.commit_step(key, task, {
                "step_id": step, "generation_index": generation, "event_status": "context_failure",
                "code": "INPUT_TOO_LARGE", "calls": [], "results": [],
                "remaining_before": remaining(start, c), "remaining_after": remaining(start, c),
            })
            return
        capacity_predict = True
    else:
        capacity_predict = False
    names = [tool["function"]["name"] for tool in tools]
    runtime = {**c, "_sample_recovery": max(0, task.get("sample_runs", 1) - 1)}
    raw, aid = request_model(store, runtime, "AGENT", key, step, generation, payload)
    calls = []
    diagnostics = {}
    try:
        message, calls = tool_response(raw, start["messages"])
        if any(call["name"] not in names for call in calls):
            raise CallError("UNDISCLOSED_TOOL", "Called a tool not disclosed this round.")
        predictions = [call for call in calls if call["name"] == "predict"]
        predicted = [validate_prediction(arguments(call), classes) for call in predictions]
        if len(set(predicted)) > 1:
            raise CallError("CONFLICTING_PREDICTIONS", "Conflicting predictions.")
        structural = 0
        for call in calls:
            if call["name"] in ("search_neighbors", "expand_community"):
                prepare_search(call)
                structural += call["structural_count"]
        if not predictions and not structural:
            raise CallError("INVALID_SEARCH", "No structurally valid search pair.")
        if not predictions:
            state, results = pack_tool_batch(
                data, start, message, calls, c, counter, schemas, repeat=task["repeat_id"],
                retrieval=retrieval, diagnostics=diagnostics,
            )
            signature = invalid_signature(calls, results) if state is not None else None
            if signature and signature == start.get("last_invalid_signature"):
                raise CallError("REPEATED_INVALID_ACTION", "Repeated invalid search without progress.")
            if state is not None:
                state["last_invalid_signature"] = signature
    except RetrievalError as error:
        # Discard the in-progress tool batch without rejecting the model request.
        for trace in diagnostics.values():
            if trace["status"] in ("ok", "partial", "empty"):
                trace["status"] = "rolled_back"
            trace.update(returned=[], returned_count=0, new_count=0, seen_count=0, evidence_chars=0)
            for candidate in trace.get("selected", []):
                candidate["delivered"] = False
        task.update(status="data_failure", failure_code=error.code, prediction=None,
                    state=start, active=None)
        task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - started
        store.commit_step(key, task, {
            "step_id": step, "generation_index": generation, "event_status": "retrieval_failure",
            "code": error.code, "attempt_id": aid, "calls": calls, "results": [],
            "retrieval": list(diagnostics.values()),
            "remaining_before": remaining(start, c), "remaining_after": remaining(start, c),
        }, failure={
            "owner": key, "step_id": step, "generation_index": generation,
            "attempt_id": aid, "code": error.code, "message": str(error), "exposed": False,
        })
        return
    except CallError as error:
        task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - started
        failure = {
            "owner": key, "step_id": step, "generation_index": generation,
            "attempt_id": aid, "code": error.code, "message": str(error), "exposed": False,
        }
        event = None
        failure["calls"] = calls
        if generation and error.code == "REPEATED_INVALID_ACTION":
            consumed = store.db.execute(
                "SELECT count(DISTINCT step || ':' || generation) FROM requests WHERE owner=? AND status <> 'prepared'",
                (key,),
            ).fetchone()[0]
            can_predict = (
                remaining(start, c)["model_rounds"] > 0
                and consumed < integer(c, "AGENT_MAX_MODEL_ROUNDS", 14, 1)
            )
            if can_predict:
                start = copy.deepcopy(start)
                start["force_submit_next"] = True
                start["forced_prediction_reason"] = "repeated_invalid_action"
                start["last_invalid_signature"] = None
                task.update(state=start, active=None)
                event = {
                    "step_id": step, "generation_index": generation, "event_status": "repeat_error_predict_only",
                    "code": error.code, "attempt_id": aid, "calls": calls, "results": [],
                    "retrieval": list(diagnostics.values()),
                    "remaining_before": remaining(active["start"], c), "remaining_after": remaining(start, c),
                }
                store.commit_step(key, task, event, rejection=(aid, failure))
                return
        if generation:
            task.update(status="protocol_failure", failure_code=error.code, prediction=None,
                        state=start, active=None)
            event = {
                "step_id": step, "generation_index": generation, "event_status": "invalid_call",
                "code": error.code, "attempt_id": aid, "calls": calls, "results": [],
                "retrieval": list(diagnostics.values()),
                "remaining_before": remaining(start, c), "remaining_after": remaining(start, c),
            }
        else:
            active["generation"] = 1
            active["retry_prompt"] = retry_prompt(error.code)
        store.commit_step(key, task, event, rejection=(aid, failure))
        return

    if predictions:
        state = copy.deepcopy(start)
        selected = predictions[0]
        results = [
            {"accepted": True} if call is selected else {"status": "skipped_after_predict"}
            for call in calls
        ]
        state["messages"] = start["messages"] + [assistant_message(message, calls)] + tool_messages(calls, results)
        rem = remaining(start, c)
        if start.get("forced_prediction_reason"):
            trigger = start["forced_prediction_reason"]
        elif capacity_predict or start.get("force_submit_next"):
            trigger = "context_replan"
        elif names != ["predict"]:
            trigger = "model"
        elif not rem["model_rounds"]:
            trigger = "round_limit"
        elif not rem["graph_tool_calls"]:
            trigger = "graph_budget"
        else:
            trigger = "no_available_query"
        task.update(status="submitted", prediction=predicted[0], reason=selected["reason"],
                    submit_trigger=trigger,
                    submit_after_failed_tool_round=start.get("last_event_status") == "tool_failed")
        event_status = "submitted"
    else:
        if state is None:
            state = copy.deepcopy(start)
            state["force_submit_next"] = True
            budget = remaining(start, c)
            for call, result in zip(calls, results, strict=True):
                clean = result_shell(call)
                clean.update(status="context_limited", budget=budget["graph_tool_calls"])
                if "fine_grained_queries" in budget:
                    clean["fine_grained_budget"] = budget["fine_grained_queries"]
                result.clear()
                result.update(clean)
            event_status = "context_replan"
        else:
            rows = [row for result in results for row in result["by_source"]]
            ok = sum(row["status"] in ("ok", "empty", "exhausted") for row in rows)
            failed = len(rows) - ok + sum(result["error"] is not None for result in results)
            partial = any(row["status"] == "partial" for row in rows)
            event_status = (
                "tool_partial" if partial or (ok and failed) else "tool_failed" if failed else "tool_ok"
            )
            state["counts"][event_status + "_rounds"] += 1
            state["counts"]["rounds_with_new_evidence"] += any(r["new_evidence"] for r in results)
    state["status"] = task["status"]
    state["last_event_status"] = event_status
    if step == 1:
        actions = []
        for call in calls:
            name = call["name"]
            if name == "search_neighbors":
                queries = call.get("queries")
                for item in queries if isinstance(queries, list) else []:
                    center = item.get("center") if isinstance(item, dict) else None
                    level = center[:2] if isinstance(center, str) else ""
                    actions.append({"F:": "fine_neighbors", "C:": "coarse_neighbors"}.get(level, name))
                if not queries:
                    actions.append(name)
            else:
                actions.append(name)
        state["first_action"] = "predict" if predictions else "+".join(dict.fromkeys(actions))
    task.update(state=state, active=None)
    task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - started
    store.commit_step(key, task, {
        "step_id": step, "generation_index": generation, "accepted_attempt_id": aid,
        "event_status": event_status, "calls": calls, "results": results,
        "retrieval": list(diagnostics.values()),
        "duplicate_predictions": max(0, len(predictions) - 1),
        "new_evidence_count": sum(len(r.get("new_evidence", [])) for r in results),
        "remaining_before": remaining(start, c), "remaining_after": remaining(state, c),
        "submit_trigger": task.get("submit_trigger"),
    })


def temporary_io(error):
    if isinstance(error, sqlite3.OperationalError):
        code = getattr(error, "sqlite_errorcode", None)
        return code is not None and code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_IOERR)
    return isinstance(error, OSError) and error.errno in (errno.EAGAIN, errno.EBUSY, errno.EINTR, errno.ETIMEDOUT)


def run_sample_turns(store, key, data, c, classes, tools, counter, *, retrieval=None):
    retrieval = retrieval or Retrieval(data, RetrievalSettings.from_config(c))
    task = store.task(key)
    task.pop("next_retry_at", None)
    task["status"] = "running"
    task["sample_runs"] = task.get("sample_runs", 0) + 1
    store.save_task(key, task)
    turn_started = time.monotonic()
    try:
        while task["status"] == "running":
            turn_started = time.monotonic()
            handle_round(store, key, task, data, c, classes, tools, counter, retrieval=retrieval)
        return task["status"], None
    except Exception as error:
        # In-memory state can be ahead of the last successful SQLite commit.
        task = store.task(key)
        if task["status"] == "submitted":
            return "submitted", None
        if isinstance(error, RetryLater) or temporary_io(error):
            status = "retry_pending"
            task["next_retry_at"] = time.time() + integer(c, "RETRY_COOLDOWN_SECONDS", 60)
            code = "TEMPORARY_API" if isinstance(error, RetryLater) else "LOCAL_IO"
        elif isinstance(error, ContextFailure):
            status, code = "context_failure", "CONTEXT_TOO_LARGE"
        elif isinstance(error, ConfigFailure):
            status, code = "config_failure", "CONFIG_FAILURE"
        else:
            status, code = "data_failure", "LOCAL_DATA_OR_IMPLEMENTATION_FAILURE"
        from multigrain.infra.files import redact

        task.update(status=status, prediction=None, failure_code=redact(str(error)))
        task["elapsed_seconds"] = task.get("elapsed_seconds", 0) + time.monotonic() - turn_started
        store.save_task(key, task)
        store.failure(
            owner=key,
            code=code,
            message=str(error),
            traceback=traceback.format_exc(),
            exposed=False,
        )
        return status, task.get("next_retry_at")
