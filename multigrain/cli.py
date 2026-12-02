"""Argument handling for both the unified CLI and historical entry points."""

import argparse
import json
import sys

from multigrain import api
from multigrain.infra.concurrency import StageBusy
from multigrain.infra.errors import ConfigFailure, RetryLater


def add_options(parser, action, legacy=False):
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--config", help="Path to a public YAML configuration")
    inputs.add_argument("--env", help="Import a legacy public experiment env")
    parser.set_defaults(legacy=legacy)
    parser.add_argument("--project-root", help="Base for paths in public YAML")
    if action in ("infer", "preview"):
        parser.add_argument("--experiment-id")
        parser.add_argument("--target-split", choices=("train", "val", "test"))
        parser.add_argument("--target-limit", type=int)
        parser.add_argument("--target-seed", type=int)
        parser.add_argument("--target-plan")
    if action == "infer":
        parser.add_argument("--capability-only", action="store_true")
    if action in ("evaluate", "diagnose"):
        parser.add_argument("--experiment", "--experiment-dir", dest="experiment")
        parser.add_argument("--modes", nargs="+")
        parser.add_argument("--targets", nargs="+", type=int)
    if action == "evaluate":
        parser.add_argument("--limit", type=int)
        parser.add_argument("--repeat-ids", nargs="+", type=int)
    if action == "diagnose":
        parser.add_argument("--correct", choices=("yes", "no"))
    if action == "retrieval":
        parser.add_argument("--target", required=True, type=int)
        parser.add_argument("--center", required=True)
        parser.add_argument("--operation", default="search_neighbors",
                            choices=("search_neighbors", "expand_community"))
        parser.add_argument("-k", required=True, type=int)
        parser.add_argument("--semantic-weight", type=float)


def dispatch(args):
    source = args.config or args.env
    if source is None:
        source = "experiment.env" if args.legacy else "configs/cora.yaml"
    cfg = api.load_config(source, project_root=args.project_root)
    action = args.action
    if action in ("infer", "preview"):
        overrides = {
            name: getattr(args, name) for name in ("target_split", "target_limit", "target_seed")
            if getattr(args, name) is not None
        }
        if (args.target_plan or cfg.dataset.target_plan) and overrides:
            raise ConfigFailure("A fixed target plan cannot be combined with split, limit or seed overrides")
        if args.experiment_id:
            overrides["run_id"] = args.experiment_id
        if args.target_plan:
            cfg.dataset.target_plan = args.target_plan
        cfg = cfg.with_overrides({"experiment": overrides})
        if action == "preview":
            print(json.dumps(api.preview_experiment(cfg), ensure_ascii=False, indent=2))
            return 0
        return api.run_experiment(cfg, authorize=True, capability_only=args.capability_only).exit_code
    if action == "build":
        api.build_graph(cfg, authorize=True)
        return 0
    if action == "evaluate":
        options = {name: getattr(args, name) for name in ("modes", "limit", "repeat_ids", "targets")
                   if getattr(args, name) is not None}
        result = api.evaluate_experiment(args.experiment, config=cfg, **options)
        print(json.dumps(result.get("tables", result["summary_rows"]), ensure_ascii=False, indent=2))
        return 0
    if action == "diagnose":
        result = api.analyze_trajectories(
            args.experiment, config=cfg, modes=args.modes, targets=args.targets,
            correct=None if args.correct is None else args.correct == "yes",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    result = api.analyze_retrieval(cfg, target_id=args.target, center=args.center,
                                   operation=args.operation, k=args.k, semantic_weight=args.semantic_weight)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main(argv=None, *, legacy_action=None):
    if legacy_action:
        parser = argparse.ArgumentParser()
        parser.set_defaults(action=legacy_action)
        add_options(parser, legacy_action, legacy=True)
    else:
        parser = argparse.ArgumentParser(prog="python -m multigrain")
        choices = parser.add_subparsers(dest="action", required=True)
        for action in ("build", "infer", "evaluate", "diagnose", "preview", "retrieval"):
            add_options(choices.add_parser(action), action)
    try:
        return dispatch(parser.parse_args(argv))
    except (ConfigFailure, StageBusy, RetryLater, FileNotFoundError, ValueError) as error:
        from multigrain.infra.files import redact

        message = error.strerror if isinstance(error, FileNotFoundError) else str(error)
        print(redact(message), file=sys.stderr)
        return 2


def legacy_main(action):
    raise SystemExit(main(legacy_action=action))
