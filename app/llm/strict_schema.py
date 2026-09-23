"""Pydantic JSON schema -> the strict-tool schema vocabulary.

``strict_node`` rewrites one schema node (recursively) so the API's
structured-output grammar accepts it:

- ``oneOf`` becomes ``anyOf`` (the supported combinator), the OpenAPI-only
  ``discriminator`` block is dropped, ``const`` becomes a one-value ``enum``;
- every object is closed (``additionalProperties: false``) and lists every
  property as ``required`` -- a strict tool always supplies every field, so
  optional fields are nullable, never absent;
- keywords the grammar does not support (``minimum``, ``exclusiveMinimum``,
  ``maximum``, ``multipleOf``, ``minLength``, ``maxLength``, ``pattern``,
  ``maxItems``, ``minItems`` > 1, ``default``) are removed from the wire
  schema and folded into the node's ``description`` as a prose hint -- the
  same policy the SDK's own ``lib/_parse/_transform.py`` applies to
  ``output_format`` schemas.  Every removed constraint is still enforced by
  pydantic when the response is validated, and a violation feeds the repair
  loop.
"""

from __future__ import annotations

from typing import Any

_SUPPORTED_STRING_FORMATS = {
    "date-time", "time", "date", "duration", "email", "hostname", "uri",
    "ipv4", "ipv6", "uuid",
}


def strict_node(node: Any) -> Any:
    """Rewrite one JSON-schema node into the strict-tool vocabulary."""
    if not isinstance(node, dict):
        return node
    src = dict(node)
    out: dict[str, Any] = {}

    defs = src.pop("$defs", None)
    if defs is not None:
        out["$defs"] = {name: strict_node(sub) for name, sub in defs.items()}

    ref = src.pop("$ref", None)
    if ref is not None:
        out["$ref"] = ref
        return out

    src.pop("discriminator", None)  # OpenAPI-only; not a validation keyword
    src.pop("default", None)  # strict tools always supply every field

    type_ = src.pop("type", None)
    combinator_seen = False
    for comb in ("anyOf", "oneOf", "allOf"):
        variants = src.pop(comb, None)
        if isinstance(variants, list):
            key = "allOf" if comb == "allOf" else "anyOf"
            out.setdefault(key, []).extend(strict_node(v) for v in variants)
            combinator_seen = True
    if not combinator_seen:
        if type_ is None:
            raise ValueError("schema node needs a 'type' or a combinator")
        out["type"] = type_

    enum = src.pop("enum", None)
    if isinstance(enum, list):
        out["enum"] = enum
    if "const" in src:
        const = src.pop("const")
        out.setdefault("enum", [const])

    for key in ("description", "title"):
        if key in src:
            out[key] = src.pop(key)

    if type_ == "object":
        props = src.pop("properties", {}) or {}
        out["properties"] = {k: strict_node(v) for k, v in props.items()}
        src.pop("additionalProperties", None)
        src.pop("required", None)
        out["additionalProperties"] = False
        out["required"] = list(out["properties"].keys())
    elif type_ == "string":
        fmt = src.pop("format", None)
        if fmt in _SUPPORTED_STRING_FORMATS:
            out["format"] = fmt
        elif fmt:
            src["format"] = fmt
    elif type_ == "array":
        items = src.pop("items", None)
        if items is not None:
            out["items"] = strict_node(items)
        min_items = src.pop("minItems", None)
        if min_items in (0, 1):
            out["minItems"] = min_items
        elif min_items is not None:
            src["minItems"] = min_items

    if src:  # unsupported constraints -> prose hint the model can follow
        hint = "{" + ", ".join(f"{k}: {v}" for k, v in src.items()) + "}"
        desc = out.get("description")
        out["description"] = f"{desc}\n\n{hint}" if desc else hint
    return out


__all__ = ["strict_node"]
