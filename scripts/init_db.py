"""
Database initialization script.

Creates the monitoring.db SQLite file and all tables defined in api/db.py.
Safe to run multiple times — uses CREATE TABLE IF NOT EXISTS under the hood.

Usage:
    python scripts/init_db.py
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path so we can import config and api.db
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from api.db import Base, engine
import config


def main() -> None:
    """Create all ORM-defined tables in the SQLite database."""
    print(f"[init_db] Database URL: {config.MONITORING_DB_URL}")
    Base.metadata.create_all(bind=engine)
    print(f"[init_db] Tables created in {config.MONITORING_DB_PATH}")

    # List tables for confirmation
    from sqlalchemy import inspect
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    for table in tables:
        columns = [col["name"] for col in inspector.get_columns(table)]
        print(f"  [OK] {table}: {columns}")

    print("[init_db] Done.")


if __name__ == "__main__":
    main()
