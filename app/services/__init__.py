"""Service layer: the pipeline orchestrator, the asyncio worker and the
single metering write path (SPEC sections 3, 8.4, 10)."""

from app.services.metering import METRICS, record

__all__ = ["METRICS", "record"]
