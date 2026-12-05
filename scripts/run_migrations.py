
import argparse
import os
import hashlib
import re
import time
from pathlib import Path

import psycopg
from psycopg import sql

from app.core.config import settings
from app.database.targets import require_database_target
from app.database.test_target import check_connected_database, require_test_database


BASE_DIR = Path(__file__).resolve().parents[1]
MIGRATION_DIR = BASE_DIR / "sql" / "migrations"

MIGRATION_LOCK_ID = 748291001


CREATE_HISTORY_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    migration_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,
    migration_number INTEGER NOT NULL UNIQUE
        CHECK (migration_number > 0),
    migration_name VARCHAR(255) NOT NULL UNIQUE,
    checksum VARCHAR(64) NOT NULL
        CHECK (checksum ~ '^[0-9a-f]{64}$'),
    execution_time_ms DOUBLE PRECISION
        CHECK (execution_time_ms >= 0),
    application_method VARCHAR(20) NOT NULL
        CHECK (
            application_method IN ('executed', 'baseline')
        ),
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def get_connection(database=None):
    return psycopg.connect(
        host=settings.db_host,
        port=settings.db_port,
        dbname=settings.db_name if database is None else database,
        user=settings.db_user,
        password=settings.db_password,
        autocommit=True,
        connect_timeout=10,
        sslmode=os.getenv("DB_SSLMODE", "prefer"),
    )


def calculate_checksum(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def get_migration_files():
    migrations = {}

    for path in MIGRATION_DIR.glob("*.sql"):
        match = re.fullmatch(
            r"(\d+)_([a-zA-Z0-9_]+)\.sql",
            path.name,
        )

        if not match:
            raise RuntimeError(
                f"Invalid migration filename: {path.name}"
            )

        number = int(match.group(1))

        if number <= 0 or number in migrations:
            raise RuntimeError(
                f"Invalid or duplicate migration number: {number}"
            )

        migrations[number] = path

    if not migrations:
        raise RuntimeError("No migration files found.")

    return dict(sorted(migrations.items()))


def get_applied_migrations(cursor):
    cursor.execute("""
        SELECT
            migration_number,
            migration_name,
            checksum
        FROM schema_migrations
        ORDER BY migration_number;
    """)

    return {
        row[0]: {
            "name": row[1],
            "checksum": row[2],
        }
        for row in cursor.fetchall()
    }


def validate_history(migrations, applied):
    for number, record in applied.items():

        if number not in migrations:
            raise RuntimeError(
                f"Applied migration {number} is missing."
            )

        path = migrations[number]

        if path.name != record["name"]:
            raise RuntimeError(
                f"Applied migration renamed: {path.name}"
            )

        checksum = calculate_checksum(path.read_bytes())

        if checksum != record["checksum"]:
            raise RuntimeError(
                f"Checksum mismatch: {path.name}. "
                "Do not modify applied migrations."
            )


def prepare_sql(content: bytes):
    sql = content.decode("utf-8-sig").strip()

    # Existing migrations contain outer BEGIN/COMMIT.
    # Remove these wrappers so Python can manage
    # the migration and history insert atomically.

    lines = sql.splitlines()

    meaningful = [
        i for i, line in enumerate(lines)
        if line.strip()
        and not line.strip().startswith("--")
    ]

    if not meaningful:
        raise RuntimeError("Empty migration file.")

    first = meaningful[0]
    last = meaningful[-1]

    has_begin = lines[first].strip().upper() == "BEGIN;"
    has_commit = lines[last].strip().upper() == "COMMIT;"

    if has_begin != has_commit:
        raise RuntimeError(
            "Migration has incomplete transaction wrappers."
        )

    if has_begin and has_commit:
        lines[first] = ""
        lines[last] = ""

    sql = "\n".join(lines).strip()

    if not sql:
        raise RuntimeError("Empty migration SQL.")

    return sql


def record_migration(
    cursor,
    number,
    name,
    checksum,
    execution_time,
    method,
):
    cursor.execute(
        """
        INSERT INTO schema_migrations (
            migration_number,
            migration_name,
            checksum,
            execution_time_ms,
            application_method
        )
        VALUES (%s, %s, %s, %s, %s);
        """,
        (
            number,
            name,
            checksum,
            execution_time,
            method,
        ),
    )


def baseline_migrations(
    connection,
    migrations,
    applied,
    through,
):
    if applied:
        raise RuntimeError(
            "Baseline requires an empty migration history."
        )

    selected = [
        (number, path)
        for number, path in migrations.items()
        if number <= through
    ]

    if [number for number, _ in selected] != list(
        range(1, through + 1)
    ):
        raise RuntimeError(
            "Baseline migration sequence is incomplete."
        )

    print(
        "Registering previously verified migrations."
    )

    with connection.transaction():
        with connection.cursor() as cursor:

            for number, path in selected:
                content = path.read_bytes()

                prepare_sql(content)

                checksum = calculate_checksum(content)

                record_migration(
                    cursor,
                    number,
                    path.name,
                    checksum,
                    None,
                    "baseline",
                )

                print(f"[BASELINE] {path.name}")

    print("BASELINE COMPLETED")


def execute_migrations(
    connection,
    migrations,
    applied,
    through,
):
    for number, path in migrations.items():

        if number > through:
            continue

        if number in applied:
            print(f"[SKIP] {path.name}")
            continue

        if applied and number < max(applied):
            raise RuntimeError(
                f"Out-of-order migration: {path.name}"
            )

        content = path.read_bytes()
        checksum = calculate_checksum(content)
        sql = prepare_sql(content)

        print(f"[RUNNING] {path.name}")

        start = time.perf_counter()

        with connection.transaction():
            with connection.cursor() as cursor:

                cursor.execute(sql)

                execution_time = (
                    time.perf_counter() - start
                ) * 1000

                record_migration(
                    cursor,
                    number,
                    path.name,
                    checksum,
                    execution_time,
                    "executed",
                )

        applied[number] = {
            "name": path.name,
            "checksum": checksum,
        }

        print(
            f"[PASS] {path.name} "
            f"({execution_time:.2f} ms)"
        )


def create_test_database(database):
    require_test_database(database)
    create_isolated_database("synthetic", database)


def create_isolated_database(mode, database):
    if mode not in ("synthetic", "real-data-preview"):
        raise ValueError("Database creation is only available for isolated modes.")
    require_database_target(mode, database)
    with get_connection("postgres") as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_database()")
            check_connected_database(cursor.fetchone()[0], "postgres")
            try:
                cursor.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(
                    sql.Identifier(database)
                ))
            except psycopg.errors.DuplicateDatabase:
                print(f"Using existing isolated database {database}")
            else:
                print(f"Created isolated database {database}")


def run_migrations(through, baseline=False, *, test_database=None, create_database=False, preview_database=None):
    if through >= 9 and preview_database != "hospital_ai_real_preview":
        raise ValueError("Migration 009 requires --preview-database hospital_ai_real_preview.")
    if preview_database is not None:
        require_database_target("real-data-preview", preview_database)
        if test_database is not None or create_database or baseline:
            raise ValueError("Preview migrations require an explicit isolated target and forward execution.")
    if create_database or test_database is not None:
        require_test_database(test_database)
        if baseline:
            raise ValueError("Test database initialization requires executing migrations.")
    print("=" * 65)
    print("AI HOSPITAL PROJECT - DATABASE MIGRATIONS")
    print("=" * 65)

    migrations = get_migration_files()

    if through not in migrations:
        raise RuntimeError(
            f"Migration {through} does not exist."
        )

    if create_database:
        create_test_database(test_database)

    target = preview_database or test_database or settings.db_name
    with get_connection(target) as connection:
        with connection.cursor() as cursor:

            cursor.execute("SELECT current_database()")
            check_connected_database(cursor.fetchone()[0], target)

            cursor.execute(
                "SELECT pg_advisory_lock(%s);",
                (MIGRATION_LOCK_ID,),
            )

            try:
                cursor.execute(CREATE_HISTORY_TABLE)

                applied = get_applied_migrations(cursor)

                validate_history(migrations, applied)

                if baseline:
                    baseline_migrations(
                        connection,
                        migrations,
                        applied,
                        through,
                    )
                else:
                    execute_migrations(
                        connection,
                        migrations,
                        applied,
                        through,
                    )

            finally:
                cursor.execute(
                    "SELECT pg_advisory_unlock(%s);",
                    (MIGRATION_LOCK_ID,),
                )

    print("=" * 65)
    print("ALL SELECTED MIGRATIONS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AI Hospital Project migration manager"
    )

    parser.add_argument(
        "--through",
        type=int,
        required=True,
        help="Highest migration number to process",
    )

    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Register previously verified migrations",
    )

    parser.add_argument("--test-database", help="Explicit isolated target (hospital_ai_test)")
    parser.add_argument("--preview-database", help="Explicit isolated real preview target")
    parser.add_argument("--create-test-database", action="store_true")
    args = parser.parse_args()

    try:
        run_migrations(
            through=args.through,
            baseline=args.baseline,
            test_database=args.test_database,
            create_database=args.create_test_database,
            preview_database=args.preview_database,
        )

    except Exception as error:
        if args.test_database is not None or args.create_test_database:
            from app.database.test_target import safe_database_error

            print(f"[FAIL] {safe_database_error(error)}")
        else:
            print(f"[FAIL] {error}")
        raise SystemExit(1)

