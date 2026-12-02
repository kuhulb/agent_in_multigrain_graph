"""Start/status/stop only this project's dedicated model process."""

import argparse
import json
import os
from pathlib import Path
import sys
import signal
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from multigrain.infra.paths import project_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["start", "stop", "status"])
    args = p.parse_args()
    pidfile = project_path(ROOT, "workspace/runtime/run/model_server.pid")
    logfile = project_path(ROOT, "workspace/runtime/logs/model_server.log")
    script = ROOT / "scripts/serve_model.py"
    if args.action == "stop":
        if pidfile.exists():
            pid = int(pidfile.read_text())
            cmd = Path(f"/proc/{pid}/cmdline")
            if cmd.exists() and str(script).encode() in cmd.read_bytes():
                os.kill(pid, signal.SIGTERM)
            pidfile.unlink(missing_ok=True)
        return
    try:
        with urllib.request.urlopen("http://127.0.0.1:18082/health", timeout=2) as r:
            print(r.read().decode())
            return
    except Exception:
        if args.action == "status":
            raise SystemExit("Model service is not ready")
    if pidfile.exists():
        pid = int(pidfile.read_text())
        cmd = Path(f"/proc/{pid}/cmdline")
        if cmd.exists() and str(script).encode() in cmd.read_bytes():
            print(
                json.dumps(
                    {
                        "pid": pid,
                        "status": "still_starting",
                        "log": str(logfile),
                    }
                )
            )
            return
    for path in (pidfile, logfile):
        path.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("ab") as log:
        proc = subprocess.Popen(
            [
                str(ROOT / ".venv/bin/python"),
                str(script),
                "--model",
                str(project_path(ROOT, "workspace/models/Qwen3-4B-Instruct-2507")),
            ],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            env=dict(os.environ, HF_HOME=str(ROOT / ".cache/huggingface"), PYTHONUNBUFFERED="1"),
        )
    pidfile.write_text(str(proc.pid))
    print(json.dumps({"pid": proc.pid, "log": str(logfile)}))


if __name__ == "__main__":
    main()
