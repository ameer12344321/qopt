"""CLI onboarding: create a tenant and print its API key ONCE (works offline).

    python scripts/create_tenant.py --name acme [--db-path ./qopt.db]

Every tenant is identical -- there are no plans -- so the only thing to choose
is the display name.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.config import get_settings  # noqa: E402
from app.store import db as db_module  # noqa: E402
from app.store import tenants as tenants_repo  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Create a QOPT tenant (the key is shown once).")
    parser.add_argument("--name", required=True, help="tenant display name")
    parser.add_argument("--db-path", default=None, help="SQLite path (default: QOPT_DB_PATH / ./qopt.db)")
    args = parser.parse_args(argv)

    db_path = args.db_path or get_settings().db_path
    db_module.migrate(db_path)
    created = tenants_repo.create_tenant(args.name, db_path=db_path)
    print(f"tenant_id: {created['id']}")
    print(f"name:      {created['name']}")
    print(f"api_key:   {created['api_key']}")
    print("This key is shown once; store it now.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
