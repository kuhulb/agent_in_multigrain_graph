"""Compatibility imports for the former build_coarse_graph.py entry point."""

from multigrain.graph.build import build as build, main as main
from multigrain.graph.coarsening import make_coarse as make_coarse
from multigrain.graph.dataset import fine_text as fine_text, load_raw_graph as load_raw_graph
from multigrain.graph.embeddings import (
    chunk_ranges as chunk_ranges,
    encode_artifacts as encode_artifacts,
)
from multigrain.graph.summarization import (
    prepare_summary as prepare_summary,
    prompt_type as prompt_type,
    summarize_pack as summarize_pack,
)
from multigrain.infra.concurrency import (
    StageBusy as StageBusy,
    bounded_jobs as bounded_jobs,
    process_lock as process_lock,
    worker_count as worker_count,
)
from multigrain.infra.config import (
    boolean as boolean,
    config_path as config_path,
    integer as integer,
    load_env as load_env,
    public_config as public_config,
    record_launch as record_launch,
    stage_fingerprint as stage_fingerprint,
)
from multigrain.infra.errors import RetryLater as RetryLater
from multigrain.infra.files import (
    atomic_bytes as atomic_bytes,
    digest as digest,
    file_hash as file_hash,
    read_json as read_json,
    write_json as write_json,
)
from multigrain.infra.llm import (
    api_runtime as api_runtime,
    request_model as request_model,
    thinking_params as thinking_params,
)
from multigrain.infra.storage import Store as Store
from multigrain.infra.usage import usage_for as usage_for
from multigrain.version import VERSION as VERSION


if __name__ == "__main__":
    main()
