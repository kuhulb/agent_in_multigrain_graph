"""Resolve deployment paths while preserving paths recorded by older runs."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_MOVES = (
    ("assets/models", "workspace/models"),
    ("data", "workspace/data"),
    ("graph_builds", "workspace/graphs"),
    ("experiments", "workspace/experiments"),
    ("reports", "workspace/reports"),
    ("incoming", "workspace/incoming"),
    ("logs", "workspace/runtime/logs"),
    ("run", "workspace/runtime/run"),
    ("private", "workspace/private"),
)


def project_path(base, value, *, project_root=None):
    """Support old and new paths, and leave locations outside the project alone."""
    root = Path(os.path.abspath(project_root or base))
    path = Path(value).expanduser()
    # Preserve interpreter symlinks, which determine the active virtual environment.
    path = Path(os.path.abspath(Path(base) / path))
    for old, new in WORKSPACE_MOVES:
        source, destination = root / old, root / new
        if path.is_relative_to(source) and not path.exists():
            if destination.exists() or (not source.exists() and (root / "workspace").is_dir()):
                return destination / path.relative_to(source)
        if path.is_relative_to(destination) and not destination.exists() and source.exists():
            return source / path.relative_to(destination)
    return path
