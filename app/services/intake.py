"""Remote intake: an uploaded dataset -> the ``data`` object a job runs on.

This is the seam between "bytes arrived from another machine" and "a model
this box can compile".  Everything here runs on the desktop that owns the
solvers, which is the point: the client sends a file and a column mapping,
never a built model.

Two rules the rest of the pipeline depends on:

* **Nothing is invented.**  A mapping that cannot be satisfied raises
  ``DatasetInvalidError`` with the reason; it never fills a gap with a zero.
  Every judgement call the mapping *did* make comes back in ``assumptions``
  and is surfaced on the job.
* **The file is streamed, the model is not.**  Rows are pulled from a
  generator, so intake memory is one row wide regardless of file size.  What
  comes out has to fit in RAM to be compiled, and that is bounded by
  ``QOPT_MAX_VARS`` and ``QOPT_MAX_MATERIALIZED_BYTES``, both of which say so
  when they refuse.
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterator, Optional

from pydantic import ValidationError

from app.config import Settings
from app.datasets import mapping as mapping_mod
from app.datasets import tabular
from app.errors import (
    DatasetInvalidError,
    DatasetNotFoundError,
    DatasetNotReadyError,
    ProblemTooLargeForTierError,
    ValidationApiError,
)
from app.llm.formulator import parse_formulation, pydantic_errors_to_issues
from app.store import datasets as datasets_repo
from app.templates.registry import TEMPLATE_IDS, get_template, infer_template_id

#: rows of a secondary file (covariance / conflicts) read into memory.  A
#: covariance matrix is n x n for n assets, so this bounds n, not the upload.
MAX_SECONDARY_ROWS = 100_000


def _profile_of(row: dict[str, Any]) -> dict[str, Any]:
    profile = row.get("profile_json")
    return profile if isinstance(profile, dict) else {}


def require_dataset(
    dataset_id: str,
    tenant_id: str,
    settings: Settings,
    *,
    field: str = "data_ref.dataset_id",
) -> dict[str, Any]:
    """Fetch a ready dataset or raise the right problem response."""
    row = datasets_repo.get(dataset_id, tenant_id, db_path=settings.db_path)
    if row is None:
        raise DatasetNotFoundError(
            f"No dataset {dataset_id!r} for this tenant. Upload it with POST /v1/datasets "
            "first, or check the id.",
            details={"dataset_id": dataset_id, "field": field},
        )
    if row["status"] == datasets_repo.STATUS_FAILED:
        raise DatasetNotReadyError(
            f"Dataset {dataset_id} failed to complete: "
            f"{(row.get('error_json') or {}).get('detail', 'the upload could not be read')}",
            details={"dataset_id": dataset_id, "dataset_status": row["status"]},
        )
    if row["status"] != datasets_repo.STATUS_READY:
        raise DatasetNotReadyError(
            f"Dataset {dataset_id} is still uploading ({row['size_bytes']:,} bytes received). "
            f"POST /v1/datasets/{dataset_id}/complete when the last chunk has landed.",
            details={
                "dataset_id": dataset_id,
                "dataset_status": row["status"],
                "received_bytes": row["size_bytes"],
                "next_offset": row["size_bytes"],
            },
        )
    blob = str(row.get("blob_path") or "")
    if not blob or not os.path.exists(blob):
        raise DatasetNotReadyError(
            f"Dataset {dataset_id} is recorded as ready but its file is gone from disk; "
            "re-upload it.",
            details={"dataset_id": dataset_id},
        )
    return row


def iter_dataset_rows(row: dict[str, Any], settings: Settings) -> Iterator[dict[str, Any]]:
    """Stream a ready dataset's rows.  One row resident at a time."""
    profile = _profile_of(row)
    fmt = str(profile.get("format") or "csv")
    if fmt == "json":
        # a .json table was already parsed whole at profile time; re-read it
        obj = tabular.load_json_object(str(row["blob_path"]), settings.max_json_object_bytes)
        reprofiled = tabular.profile_json_document(obj, preview_rows=0)
        if reprofiled.get("kind") != "table":
            raise DatasetInvalidError(
                f"dataset {row['id']} is a JSON object, not a table, so it has no columns "
                "to map; submit it as data_ref with no mapping to use it as the data object "
                "directly",
                details={"dataset_id": row["id"]},
            )
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            for item in obj:
                yield {k: tabular.scalar(v) for k, v in item.items()}
            return
        columns = reprofiled["columns"]
        for line in obj[1:]:
            yield {columns[i]: (line[i] if i < len(line) else "") for i in range(len(columns))}
        return
    yield from tabular.iter_rows(
        str(row["blob_path"]),
        fmt,
        delimiter=str(profile.get("delimiter") or ","),
        encoding=str(profile.get("encoding") or "utf-8-sig"),
        columns=list(profile.get("columns") or []) or None,
    )


def load_secondary(
    dataset_id: str, tenant_id: str, settings: Settings
) -> tuple[list[str], list[dict[str, Any]]]:
    """Read a whole secondary table into memory (covariance / conflicts)."""
    row = require_dataset(dataset_id, tenant_id, settings, field="data_ref.secondary_dataset_id")
    profile = _profile_of(row)
    if profile.get("kind") != "table":
        raise DatasetInvalidError(
            f"the secondary dataset {dataset_id} is not a table; it must be a CSV or a JSON "
            "array of rows",
            details={"dataset_id": dataset_id},
        )
    columns = [str(c) for c in (profile.get("columns") or [])]
    rows: list[dict[str, Any]] = []
    for item in iter_dataset_rows(row, settings):
        rows.append(item)
        if len(rows) > MAX_SECONDARY_ROWS:
            raise DatasetInvalidError(
                f"the secondary dataset {dataset_id} has more than {MAX_SECONDARY_ROWS:,} rows; "
                "a covariance matrix or conflicts list that large cannot be held in memory",
                details={"dataset_id": dataset_id, "max_rows": MAX_SECONDARY_ROWS},
            )
    return columns, rows


def build_from_ref(
    ref: Any,
    tenant_id: str,
    problem_type: str,
    settings: Settings,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Resolve a ``data_ref`` into ``(data, assumptions, provenance)``.

    ``provenance`` records which datasets and mapping produced the model, and
    is attached to the job so an answer can always be traced back to the file
    it came from.
    """
    dataset_id = str(getattr(ref, "dataset_id", "") or "")
    ref_mapping = dict(getattr(ref, "mapping", None) or {})
    ref_options = dict(getattr(ref, "options", None) or {})
    secondary_id = getattr(ref, "secondary_dataset_id", None)

    row = require_dataset(dataset_id, tenant_id, settings)
    profile = _profile_of(row)
    provenance: dict[str, Any] = {
        "dataset_id": dataset_id,
        "filename": row.get("filename"),
        "size_bytes": row.get("size_bytes"),
        "sha256": row.get("sha256"),
        "format": profile.get("format"),
        "n_rows": profile.get("n_rows"),
    }
    if secondary_id:
        provenance["secondary_dataset_id"] = str(secondary_id)

    # (a) a ready-made JSON data object: used verbatim, no mapping involved
    if profile.get("kind") == "object":
        data = tabular.load_json_object(str(row["blob_path"]), settings.max_json_object_bytes)
        if not isinstance(data, dict) or not data:
            raise DatasetInvalidError(
                f"dataset {dataset_id} is not a non-empty JSON object",
                details={"dataset_id": dataset_id},
            )
        provenance["mode"] = "object"
        return data, [], provenance

    # (b) a table: map its columns into the template's shape
    if problem_type == "auto":
        raise DatasetInvalidError(
            "problem_type 'auto' cannot route an uploaded table: 'auto' infers the template "
            f"from a data object's top-level keys, and a CSV has none. Name the template "
            f"({', '.join(mapping_mod.MAPPABLE_TEMPLATES)}) so its column mapping can be applied",
            details={"dataset_id": dataset_id, "problem_type": problem_type},
        )
    if problem_type == "generic":
        raise DatasetInvalidError(
            "problem_type 'generic' takes a formulation object, not a table; upload the "
            "generic formulation as JSON, or name one of the five templates",
            details={"dataset_id": dataset_id, "problem_type": problem_type},
        )

    secondary = None
    if secondary_id:
        secondary = load_secondary(str(secondary_id), tenant_id, settings)

    max_rows = max(mapping_mod.DEFAULT_MAX_ROWS, int(settings.max_vars) * 10)
    data, assumptions = mapping_mod.build_data(
        problem_type,
        iter_dataset_rows(row, settings),
        mapping=ref_mapping,
        options=ref_options,
        columns=[str(c) for c in (profile.get("columns") or [])],
        secondary=secondary,
        max_rows=max_rows,
    )
    provenance["mode"] = "mapping"
    provenance["mapping"] = ref_mapping
    provenance["mapping_options"] = ref_options
    return data, assumptions, provenance


def check_materialized_size(data: Any, settings: Settings) -> int:
    """Serialize once, guard the size, return the byte count.

    The mapping's output has to be held in memory to be compiled, so this is a
    real limit and it is stated as one -- unlike the upload, which has none.
    """
    raw = json.dumps(data, separators=(",", ":"), default=str).encode("utf-8")
    cap = int(settings.max_materialized_bytes or 0)
    if cap and len(raw) > cap:
        raise DatasetInvalidError(
            f"the model built from this dataset serializes to {len(raw):,} bytes, past the "
            f"{cap:,}-byte limit on a built model (QOPT_MAX_MATERIALIZED_BYTES). The upload "
            "itself has no limit; what is bounded is the model, which has to fit in memory "
            "to be compiled. Reduce the number of rows, or raise the setting if the box has "
            "the RAM",
            details={"data_bytes": len(raw), "max_materialized_bytes": cap},
        )
    return len(raw)


def check_template_size(template: Any, data: Any, settings: Settings) -> None:
    """The pre-compile size guard SPEC 4.6 documents for ``size_estimate``.

    ``max_vars`` is the ONLY limit on how big a problem may be, so the refusal
    has to name it and nothing else.  This is a cheap early copy of the real
    gate in ``compile_ir``: ``size_estimate`` may over-estimate but must not
    under-estimate the binary count, and it excludes slack bits, so a model
    that slips past here is still refused there against the true compiled
    count.  Neither gate ever downgrades to a warning or a smaller solver.
    """
    try:
        n = int(template.size_estimate(data))
    except Exception:  # noqa: BLE001 - the estimate is an optimisation, not the gate
        return
    cap = int(settings.max_vars)
    if n <= cap:
        return
    raise ProblemTooLargeForTierError(
        f"This problem needs about {n} binary variables, above this deployment's "
        f"limit of {cap}. Reduce the problem size, or ask your operator to raise "
        "QOPT_MAX_VARS if the machine has the memory for it.",
        stage="formulating",
        details={
            "n_binary_vars": n,
            "max_vars": cap,
            "cap_kind": "deployment",
            "setting": "QOPT_MAX_VARS",
            "estimated": True,
            "template_id": str(getattr(template, "id", "")),
        },
    )


def validate_data_object(problem_type: str, data: dict[str, Any], settings: Settings) -> None:
    """Full schema + size validation of a built ``data`` object.

    Reached from three directions: an inline ``data`` (validated by the
    request schema first), a ``data_ref`` the server just built from an
    upload with a column mapping, and a table the formulation engine bound
    (``app/services/traced.py``).  The last two have had no schema check at
    all before this point, so this is where a bad mapping becomes a 422 with
    the validator list rather than a failed job.
    """
    template_id = problem_type
    if template_id == "auto":
        template_id = infer_template_id(data) or "auto"
    if template_id in TEMPLATE_IDS:
        template = get_template(template_id)
        try:
            template.data_model.model_validate(data)
        except ValidationError as exc:
            raise DatasetInvalidError(
                f"data does not match the {template_id} data schema"
                + ("" if problem_type != "auto"
                   else f" (routed to '{template_id}' by its top-level keys)"),
                errors=pydantic_errors_to_issues(exc),
                details={"template_id": template_id},
            ) from None
        check_template_size(template, data, settings)
    elif problem_type == "generic":
        body = dict(data)
        body.setdefault("kind", "generic")
        if body.get("kind") != "generic":
            raise ValidationApiError("data.kind must be 'generic' for problem_type 'generic'")
        parse_formulation(body)  # FormulationInvalidError (422) carries the issue list


__all__ = [
    "MAX_SECONDARY_ROWS",
    "build_from_ref",
    "check_materialized_size",
    "check_template_size",
    "iter_dataset_rows",
    "load_secondary",
    "require_dataset",
    "validate_data_object",
]
