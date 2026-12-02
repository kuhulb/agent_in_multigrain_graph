"""Explicit model capability probe through the shared Stage 2 CLI."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multigrain.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["--capability-only", *sys.argv[1:]], legacy_action="infer"))
