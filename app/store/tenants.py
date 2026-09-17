"""Tenants + api_keys repositories (SPEC section 8.2).

Plaintext API keys are returned exactly once (create / rotate); only the
sha256 hash is stored.  Key lookup joins ``api_keys`` on active
(``revoked_at IS NULL``) rows.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from app.security import generate_api_key, sha256_hash
from app.store.db import connect, utcnow_iso


def _tenant_dict(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "disabled": bool(row["disabled"]),
        "created_at": row["created_at"],
    }


def create_tenant(name: str, db_path: Optional[str] = None) -> dict[str, Any]:
    """Create a tenant with a fresh API key. The 'api_key' value in the
    returned dict is the plaintext key, shown exactly once.

    Every tenant is identical: there are no plans, and the only per-tenant
    switch is ``disabled``."""
    tenant_id = uuid.uuid4().hex
    api_key = generate_api_key()
    now = utcnow_iso()
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                "INSERT INTO tenants(id, name, disabled, created_at)"
                " VALUES (?, ?, 0, ?)",
                (tenant_id, name, now),
            )
            conn.execute(
                "INSERT INTO api_keys(id, tenant_id, key_hash, created_at, revoked_at)"
                " VALUES (?, ?, ?, ?, NULL)",
                (uuid.uuid4().hex, tenant_id, sha256_hash(api_key), now),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()
    return {
        "id": tenant_id,
        "name": name,
        "disabled": False,
        "created_at": now,
        "api_key": api_key,
    }


def lookup_by_key_hash(
    key_hash: str, db_path: Optional[str] = None
) -> Optional[dict[str, Any]]:
    """Resolve an active (non-revoked) key hash to its tenant, or None.
    Callers must still check tenant['disabled'] for 403 handling."""
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT t.* FROM tenants t
            JOIN api_keys k ON k.tenant_id = t.id
            WHERE k.key_hash = ? AND k.revoked_at IS NULL
            """,
            (key_hash,),
        ).fetchone()
        return _tenant_dict(row) if row else None
    finally:
        conn.close()


def get_tenant(
    tenant_id: str, db_path: Optional[str] = None
) -> Optional[dict[str, Any]]:
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM tenants WHERE id = ?", (tenant_id,)
        ).fetchone()
        return _tenant_dict(row) if row else None
    finally:
        conn.close()


def list_tenants(db_path: Optional[str] = None) -> list[dict[str, Any]]:
    """All tenants, oldest first. No key material."""
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM tenants ORDER BY created_at, id"
        ).fetchall()
        return [_tenant_dict(r) for r in rows]
    finally:
        conn.close()


def rotate_key(tenant_id: str, db_path: Optional[str] = None) -> Optional[str]:
    """Revoke every active key for the tenant and insert a fresh one,
    atomically. Returns the new plaintext key (shown once), or None when the
    tenant does not exist."""
    new_key = generate_api_key()
    now = utcnow_iso()
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            exists = conn.execute(
                "SELECT 1 FROM tenants WHERE id = ?", (tenant_id,)
            ).fetchone()
            if not exists:
                conn.execute("ROLLBACK")
                return None
            conn.execute(
                "UPDATE api_keys SET revoked_at = ?"
                " WHERE tenant_id = ? AND revoked_at IS NULL",
                (now, tenant_id),
            )
            conn.execute(
                "INSERT INTO api_keys(id, tenant_id, key_hash, created_at, revoked_at)"
                " VALUES (?, ?, ?, ?, NULL)",
                (uuid.uuid4().hex, tenant_id, sha256_hash(new_key), now),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()
    return new_key


def patch_tenant(
    tenant_id: str,
    disabled: Optional[bool] = None,
    db_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Update the disabled flag; returns the updated tenant or None."""
    sets: list[str] = []
    params: list[Any] = []
    if disabled is not None:
        sets.append("disabled = ?")
        params.append(1 if disabled else 0)
    if sets:
        conn = connect(db_path)
        try:
            conn.execute(
                f"UPDATE tenants SET {', '.join(sets)} WHERE id = ?",
                (*params, tenant_id),
            )
        finally:
            conn.close()
    return get_tenant(tenant_id, db_path=db_path)
