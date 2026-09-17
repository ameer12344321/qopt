"""API key generation, hashing and constant-time verification.

Keys look like ``qopt_sk_<token_urlsafe(32)>`` and are stored only as
sha256 hex digests (SPEC section 8.2). The plaintext is shown exactly once
at create/rotate time.
"""

from __future__ import annotations

import hashlib
import secrets

API_KEY_PREFIX = "qopt_sk_"


def generate_api_key() -> str:
    """Return a fresh plaintext API key: qopt_sk_ + token_urlsafe(32)."""
    return API_KEY_PREFIX + secrets.token_urlsafe(32)


def sha256_hash(key: str) -> str:
    """Hex sha256 digest of a plaintext key (the stored form)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# alias used by some call sites
hash_api_key = sha256_hash


def verify_key(candidate_plaintext: str, stored_hash: str) -> bool:
    """Constant-time comparison of a candidate key against a stored hash."""
    return secrets.compare_digest(sha256_hash(candidate_plaintext), stored_hash)


def constant_time_equals(a: str, b: str) -> bool:
    """Constant-time string equality (e.g. admin key checks)."""
    return secrets.compare_digest(a.encode("utf-8"), b.encode("utf-8"))
