"""Detached Linux runs with a persisted, public launch record."""

from contextlib import closing
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys

import yaml

from multigrain.infra.concurrency import process_lock
from multigrain.infra.errors import ConfigFailure
from multigrain.infra.files import atomic_bytes, digest, read_json, write_json
from multigrain.infra.yaml_config import REPOSITORY_ROOT


def _locations(config):
    run_id = config.experiment.run_id
    launch = config.base / "workspace/config/launches"
    result = config.base / config.runtime["experiment_root"] / run_id
    return result, launch / f"{run_id}.json"


def _process_identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except (FileNotFoundError, PermissionError):
        return None
    fields = stat[stat.rfind(")") + 2:].split()
    if fields[0] == "Z":
        return None
    return [boot, fields[19]]


def _is_active(record):
    identity = record.get("process_identity")
    return identity is not None and identity == _process_identity(record["pid"])


def get_status(config):
    folder, record_path = _locations(config)
    record = read_json(record_path) if record_path.is_file() else None
    counts = {}
    database = folder / "experiment.sqlite"
    if database.is_file():
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='tasks'").fetchone():
                counts = dict(db.execute("SELECT status,count(*) FROM tasks GROUP BY status"))
    return {"run_id": config.experiment.run_id, "folder": str(folder),
            "active": _is_active(record) if record else False, "launch": record, "task_statuses": counts}


def launch(config, *, confirm_run_id, resume=False):
    if confirm_run_id != config.experiment.run_id or config.legacy_run_id is not None:
        raise ConfigFailure("Confirm the run ID using a V4.5 YAML configuration")
    if not Path("/proc/sys/kernel/random/boot_id").is_file():
        raise ConfigFailure("Detached notebook launches require Linux; use the CLI on this host")
    folder, record_path = _locations(config)
    launch_root = record_path.parent
    identity = digest(config.snapshot())
    with process_lock(launch_root / "locks" / config.experiment.run_id):
        if record_path.is_file():
            previous = read_json(record_path)
            if _is_active(previous):
                raise ConfigFailure("This run already has an active notebook launch")
            if previous["config_sha256"] != identity:
                raise ConfigFailure("This run ID already has a different launch configuration")
        if (folder / "experiment.sqlite").exists() and not resume:
            raise ConfigFailure("Run exists; explicitly request resume=True")
        snapshot = launch_root / f"{config.experiment.run_id}-{identity[:16]}.yaml"
        if not snapshot.exists():
            atomic_bytes(snapshot, yaml.safe_dump(config.snapshot(), allow_unicode=True).encode())
        log = launch_root / f"{config.experiment.run_id}.log"
        argv = [sys.executable, "-m", "multigrain", "infer", "--config", str(snapshot),
                "--project-root", str(config.base)]
        with log.open("ab") as stdout:
            process = subprocess.Popen(
                argv, cwd=REPOSITORY_ROOT, stdin=subprocess.DEVNULL, stdout=stdout,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        record = {
            "pid": process.pid, "process_identity": _process_identity(process.pid),
            "run_id": config.experiment.run_id, "snapshot": str(snapshot), "log": str(log),
            "config_sha256": identity, "resume": resume,
        }
        write_json(record_path, record)
        return record


def stop(config, *, confirm_run_id):
    if confirm_run_id != config.experiment.run_id:
        raise ConfigFailure("Confirm the exact run ID")
    _, record_path = _locations(config)
    if not record_path.is_file():
        return False
    with process_lock(record_path.parent / "locks" / config.experiment.run_id):
        record = read_json(record_path)
        if not _is_active(record):
            return False
        # A pidfd binds the signal to the verified process even if the PID is reused.
        try:
            pidfd = os.pidfd_open(record["pid"])
        except ProcessLookupError:
            return False
        try:
            if not _is_active(record):
                return False
            signal.pidfd_send_signal(pidfd, signal.SIGINT)
        finally:
            os.close(pidfd)
        return True
