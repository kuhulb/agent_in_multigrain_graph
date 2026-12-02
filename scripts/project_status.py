"""Report stage counts using read-only SQLite connections."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from multigrain.infra.paths import project_path


def main():
    result = {"project": str(ROOT), "builds": {}, "experiments": {}}
    for folder in project_path(ROOT, "workspace/graphs").iterdir():
        db = folder / "build.sqlite"
        if not db.is_file():
            continue
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            counts = {
                "saved_summaries": connection.execute(
                    "SELECT count(*) FROM artifacts WHERE key LIKE 'summary:%'"
                ).fetchone()[0],
                "model_requests": connection.execute("SELECT count(*) FROM requests").fetchone()[0],
            }
        manifest = folder / "build_manifest.json"
        if manifest.is_file():
            counts["status"] = json.loads(manifest.read_text()).get("status")
        result["builds"][folder.name] = counts
    for folder in project_path(ROOT, "workspace/experiments").iterdir():
        db = folder / "experiment.sqlite"
        if not db.is_file():
            continue
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            result["experiments"][folder.name] = dict(
                connection.execute("SELECT status,count(*) FROM tasks GROUP BY status")
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
