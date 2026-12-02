"""Compatibility imports for the former evaluate.py entry point."""

from multigrain.evaluation.evaluate import (
    EVAL_VERSION as EVAL_VERSION,
    METHOD_TERMINAL as METHOD_TERMINAL,
    STATUSES as STATUSES,
    csv_output as csv_output,
    evaluate as evaluate,
    evaluate_rows as evaluate_rows,
    main as main,
)
from multigrain.evaluation.metrics import metrics as metrics, token_summary as token_summary
from multigrain.infra.config import (
    config_path as config_path,
    csv_values as csv_values,
    load_env as load_env,
)
from multigrain.infra.files import (
    atomic_bytes as atomic_bytes,
    digest as digest,
    read_json as read_json,
    write_json as write_json,
    write_jsonl as write_jsonl,
)
from multigrain.infra.storage import result_for_task as result_for_task
from multigrain.infra.usage import TOKEN_FIELDS as TOKEN_FIELDS, usage_for as usage_for


if __name__ == "__main__":
    main()
