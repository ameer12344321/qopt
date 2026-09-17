"""Entry point: ``python run.py`` -> uvicorn, single process, Windows-safe.

Env sanity checks run before the server starts; the demo tenant key (first
boot on an empty DB) is printed by the app lifespan.
"""

from __future__ import annotations

import asyncio
import os
import sys


def _windows_loop_policy() -> None:
    if sys.platform == "win32":
        policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if policy is not None:
            asyncio.set_event_loop_policy(policy())


def main() -> int:
    _windows_loop_policy()
    if sys.version_info[:2] != (3, 10):
        print(f"warning: QOPT targets Python 3.10; running {sys.version.split()[0]}", file=sys.stderr)

    from app.config import get_settings

    try:
        settings = get_settings()
    except Exception as exc:  # noqa: BLE001 - settings validation errors are user errors
        print(f"error: invalid settings: {exc}", file=sys.stderr)
        return 2

    if not settings.admin_key:
        print("warning: QOPT_ADMIN_KEY is not set - admin routes (/v1/admin/*) are disabled", file=sys.stderr)
    mode = "llm" if settings.llm_available else "offline"
    db_dir = os.path.dirname(os.path.abspath(settings.db_path)) or "."
    if not os.path.isdir(db_dir):
        print(f"error: directory for QOPT_DB_PATH does not exist: {db_dir}", file=sys.stderr)
        return 2
    if settings.worker_concurrency < 1:
        print("error: QOPT_WORKER_CONCURRENCY must be >= 1", file=sys.stderr)
        return 2
    print(
        f"QOPT starting: mode={mode} db={settings.db_path} host={settings.host} "
        f"port={settings.port} workers={settings.worker_concurrency}",
        flush=True,
    )

    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=int(settings.port),
        workers=1,
        loop="asyncio",
        log_level=str(settings.log_level).lower(),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
