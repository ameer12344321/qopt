"""Application settings (pydantic-settings) and the service limits.

Every tunable from SPEC.md section 8.5 is represented here.  Environment
variables use the ``QOPT_`` prefix except ``ANTHROPIC_API_KEY`` (which follows
the Anthropic SDK convention).  Values may also come from a local ``.env``
file (see ``.env.example``).

There are no plans, tiers or feature flags: every API key may use every
solver, every template, the LLM path, the artifacts endpoint and the whole
dashboard.  The only limits that exist are the operational guards below
(``max_vars``, ``max_time_limit_s``, ``rate_per_minute``, ``jobs_per_day``),
which protect the box from a single runaway request and apply identically to
every tenant.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime tunables (SPEC section 8.5)."""

    model_config = SettingsConfigDict(
        env_prefix="QOPT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM (optional: no key => offline mode).
    #
    # ``populate_by_name`` matters here: without it the ``validation_alias``
    # REPLACES the field name, so ``Settings(anthropic_api_key="sk-...")``
    # would be silently ignored and the process would stay in offline mode
    # (honesty audit note N-1 — the trap made three trust-layer tests vacuous
    # before it was caught).  Both spellings now work.
    anthropic_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "anthropic_api_key", "ANTHROPIC_API_KEY", "QOPT_ANTHROPIC_API_KEY"
        ),
    )
    llm_model: str = "claude-opus-5"
    # a traced formulation (every sentence quoted, a restatement) plus adaptive
    # thinking is longer than a template instance was; this is a ceiling, not a target
    llm_max_tokens_formulate: int = 16000
    llm_max_tokens_explain: int = 1500
    llm_timeout_s: float = 90.0
    llm_fallbacks: bool = True
    # The assisted check (options.assist, ASSIST_V1): its own per-request
    # timeout, because the console runs it in the background
    # (POST /v1/formulations) where no proxy cuts the request at 60 s.
    assist_timeout_s: float = 180.0
    # The key a check is signed with when POST /v1/formulate issues it, and
    # verified with when POST /v1/jobs takes it back (honesty audit AF-5).
    # Unset: a random key is made once in data_dir (assist_signing.key, mode
    # 0600) and kept.  Servers that must accept each other's checks share one
    # value; changing it refuses every check issued before.
    assist_secret: Optional[str] = None
    # POST /v1/formulations: background dry runs, held in this process's
    # memory for formulation_ttl_s after they finish.
    formulation_workers: int = 2
    formulation_ttl_s: int = 3600

    # Storage
    db_path: str = "./qopt.db"

    # Admin auth (required to serve admin routes)
    admin_key: Optional[str] = None

    # Server
    host: str = "127.0.0.1"
    port: int = 8000
    worker_concurrency: int = 2

    # Solver / compiler tunables
    exact_max_vars: int = 18
    # QAOA caps: the Aer CPU path stays at 24; the GPU statevector kernel may go
    # to qaoa_max_vars_gpu, always subject to the free-memory guard (SPEC 7.2).
    qaoa_max_vars: int = 24
    qaoa_max_vars_gpu: int = 30

    # GPU solvers (SPEC section 7.2 / 7.3).  auto_gpu_sb=True lets 'auto' route
    # models with more than auto_gpu_sb_min_vars variables to simulated
    # bifurcation on the GPU when a CUDA device exists and the plan includes sb;
    # 'auto' never selects qaoa in any configuration.
    auto_gpu_sb: bool = False
    auto_gpu_sb_min_vars: int = 200
    # A GPU solve waits at most this long for the exclusive GPU lease before
    # failing with SOLVER_TIMEOUT ("GPU queue full").  Finite by validation:
    # threading.Lock.acquire rejects inf/nan timeouts.
    gpu_lease_max_wait_s: float = Field(default=300.0, ge=0.0, le=86400.0)
    # GPU watchdog (services/gpu_watchdog.py): probe the CUDA connection every
    # interval, soft-repair in process, and -- when a fresh interpreter can use
    # the GPU but this process cannot -- restart the server in place (os.execv,
    # same argv/env/cwd) once no job is running.  A driver/WSL-level outage is
    # reported, not "repaired"; the GPU solvers fall back to the CPU meanwhile.
    gpu_watchdog_enabled: bool = True
    gpu_watchdog_interval_s: float = Field(default=60.0, ge=5.0)
    gpu_watchdog_initial_delay_s: float = Field(default=10.0, ge=0.0)
    gpu_watchdog_probe_timeout_s: float = Field(default=30.0, gt=0.0)
    gpu_watchdog_fresh_timeout_s: float = Field(default=120.0, gt=0.0)
    gpu_watchdog_self_restart: bool = True
    gpu_watchdog_restart_cooldown_s: float = Field(default=900.0, ge=0.0)
    # A job stuck inside a dead CUDA context never returns; after this long the
    # restart stops waiting for it (it is re-queued by the restart).
    gpu_watchdog_restart_max_defer_s: float = Field(default=900.0, gt=0.0)
    # Simulated bifurcation defaults (Goto et al. 2021), all overridable per job.
    sb_variant: str = "discrete"
    sb_num_steps: int = 1000
    sb_dt: float = 0.25
    sb_replicas: int = 512
    # Simulated quantum annealing defaults (path-integral Monte Carlo, Martonak
    # et al. 2002), all overridable per job: Trotter slices (even), sweeps, the
    # fixed inverse temperature and initial transverse field (both in units of
    # the model's RMS local field), replicas.
    sqa_trotter: int = 16
    sqa_num_sweeps: int = 200
    sqa_beta: float = 20.0
    sqa_gamma0: float = 2.0
    sqa_replicas: int = 256
    # Parallel tempering defaults (replica exchange with parallel-trial moves,
    # solvers/pt.py), all overridable per job: replicas per temperature (doubled
    # on models with penalized constraints), temperatures in the geometric
    # ladder, sweeps (one flip per chain each), sweeps between exchange rounds.
    pt_replicas: int = 16
    pt_temps: int = 16
    pt_sweeps: int = 20_000
    pt_swap_interval: int = 10
    # The T3 separation proof (QUBO_CORRECTNESS.md section 1) requires alpha >= 1.
    penalty_alpha: float = Field(default=1.0, ge=1.0)
    default_time_limit_s: float = 60.0

    # The exact classical reference (app/postprocess/reference.py, SPEC section 3
    # stage 5): every job also solves its IR exactly -- enumeration, knapsack DP,
    # Held-Karp or a HiGHS MILP -- inside min(reference_time_limit_s, 25 % of the
    # job's time limit, 25 % of the time still left).  0 disables each part.
    reference_time_limit_s: float = Field(default=10.0, ge=0.0)
    # knapsack DP table: items x (integer-scaled capacity + 1) cells, one byte each
    reference_dp_max_cells: int = Field(default=20_000_000, ge=0)
    # Held-Karp is O(n^2 2^n) in exact Python integers: 12 cities take ~15 ms
    reference_held_karp_max_cities: int = Field(default=12, ge=0, le=16)
    # HiGHS model size: columns = variables + product and bit auxiliaries
    reference_milp_max_columns: int = Field(default=200_000, ge=0)

    # Compiler verification / integer scaling (QUBO_CORRECTNESS.md section 6)
    verify_exhaustive_max: int = 16
    verify_samples: int = 128
    snap_max_denom: int = 1_000_000
    slack_max_bits: int = 32
    int_scale_cap: int = 10**9

    # Service limits (SPEC section 8.3).  Deployment-wide operational guards,
    # identical for every tenant -- NOT feature gates.  The defaults are the
    # widest the service has ever offered, so no tenant is narrower here than
    # it was under the old plan table.  Authentication, the ``disabled`` flag
    # and the certificate gate are unaffected by these values.
    #
    #   max_vars         largest compiled QUBO the box will accept (memory guard)
    #   max_data_bytes   largest serialized ``data`` payload accepted at intake
    #   max_time_limit_s ceiling for options.time_limit_s (clamped, with a warning)
    #   rate_per_minute  per-tenant token-bucket capacity (abuse guard)
    #   jobs_per_day     daily job cap per tenant; None (the default) = unlimited
    max_vars: int = Field(default=10_000, ge=1)
    # Intake payload guard.  The whole body is read into memory, parsed to
    # Python objects, then re-serialized twice (the size check itself, and
    # ``request_json`` for SQLite).  Measured on this stack, peak RSS is about
    # 12.5x the raw payload across 0.6-9 MB, so the 8 MB default costs roughly
    # 100 MB per in-flight request.  This is a memory guard, NOT a problem-size
    # limit: how big a MODEL may be is ``max_vars`` alone.
    max_data_bytes: int = Field(default=8 * 1024 * 1024, ge=1024)
    max_time_limit_s: float = Field(default=300.0, gt=0.0)
    rate_per_minute: int = Field(default=600, ge=1)
    jobs_per_day: Optional[int] = Field(default=None, ge=1)

    # --- Remote intake (SPEC section 5 "Datasets"): the path other machines
    # use to get a dataset onto this box.  A dataset is uploaded in chunks that
    # are streamed straight to disk, so the request body is never held in
    # memory and no single request has to survive a proxy's idle timeout.
    #
    #   data_dir              where dataset blobs and materialized job data live
    #   max_upload_bytes      total size cap for ONE dataset; 0 (default) = no cap
    #   upload_chunk_bytes    chunk size advertised to clients (a per-request cap,
    #                         not a total; this is the only buffer that is held)
    #   upload_session_ttl_h  an unfinished upload is reclaimed after this long
    #   dataset_preview_rows  rows returned by GET /v1/datasets/{id} for mapping
    #   max_materialized_bytes cap on the JSON model a mapping produces, which
    #                         DOES have to fit in RAM to be compiled; 0 = no cap
    #   max_json_object_bytes cap for whole-file JSON parsing (.json is not a
    #                         streamable format); CSV/TSV/NDJSON are unaffected
    data_dir: str = "./qopt_data"
    max_upload_bytes: int = Field(default=0, ge=0)
    upload_chunk_bytes: int = Field(default=8 * 1024 * 1024, ge=64 * 1024)
    upload_session_ttl_h: int = Field(default=48, ge=1)
    dataset_preview_rows: int = Field(default=20, ge=1, le=1000)
    max_materialized_bytes: int = Field(default=512 * 1024 * 1024, ge=0)
    max_json_object_bytes: int = Field(default=256 * 1024 * 1024, ge=1024)

    # Browsers on other machines only need CORS when the page is NOT served
    # from this origin.  Comma-separated list of exact origins; "*" allows any
    # origin (never with credentials -- the API key travels in a header, which
    # a wildcard origin still permits, so keep this list explicit in practice).
    cors_origins: str = ""

    # MCP (JSON-RPC 2.0 over POST /mcp).  On by default, and it is not a second
    # surface: every tool is a thin wrapper over a /v1 route, authenticated by
    # the same X-API-Key and scoped to the same tenant.  Set false to serve REST
    # only.
    mcp_enabled: bool = True

    # Ops
    retention_days: int = 0  # 0 => keep forever
    log_level: str = "INFO"

    @property
    def llm_available(self) -> bool:
        return bool(self.anthropic_api_key)

    @property
    def cors_origin_list(self) -> list[str]:
        """``cors_origins`` split and cleaned; empty list => same-origin only."""
        return [o.strip() for o in str(self.cors_origins or "").split(",") if o.strip()]

    @property
    def blob_dir(self) -> str:
        return os.path.join(self.data_dir, "datasets")

    @property
    def materialized_dir(self) -> str:
        return os.path.join(self.data_dir, "jobs")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
