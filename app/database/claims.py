"""Claims-only engine and checked tenant transactions."""
from contextlib import contextmanager
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.core.claims_config import require_claims_target
from app.database.test_target import check_connected_database


class ClaimsUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Principal:
    tenant: UUID
    actor: UUID
    # Test principals are assigned by the server-side adapter, never request data.
    jobs: frozenset[UUID] = frozenset()


def claims_engine(config, *, purpose="application"):
    if purpose not in {"application", "worker", "reader"}:
        raise ValueError("Invalid claims runtime purpose.")
    target = require_claims_target(config.database, test_only=config.test_only)
    url = config.url()
    if url.database != target:
        raise ValueError("Claims connection target mismatch.")
    # Avoid importing Module A's production-bound engine and credential validation.
    engine = create_engine(url, pool_pre_ping=True, hide_parameters=True, connect_args={"connect_timeout": 10})

    @event.listens_for(engine, "connect")
    def verify(conn, _):
        with conn.cursor() as cursor:
            cursor.execute("SELECT current_database()")
            check_connected_database(cursor.fetchone()[0], target)
            cursor.execute("""
                SELECT NOT (r.rolsuper OR r.rolbypassrls OR r.rolcreatedb OR r.rolcreaterole
                            OR r.rolreplication OR r.rolinherit)
                    AND NOT EXISTS (SELECT 1 FROM pg_auth_members WHERE member=r.oid)
                    AND NOT has_schema_privilege(current_user,'claims_data','CREATE')
                    AND NOT has_schema_privilege(current_user,'public','CREATE')
                    AND NOT has_database_privilege(current_user,current_database(),'CREATE')
                    AND NOT has_database_privilege(current_user,current_database(),'TEMP')
                    AND NOT EXISTS (
                        SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                        WHERE n.nspname IN ('claims_data','claims_private') AND c.relowner=r.oid
                    )
                    AND 4 = (
                        SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                        WHERE n.nspname='claims_data' AND c.relrowsecurity AND c.relforcerowsecurity
                          AND c.relname IN ('claims','claim_documents','claim_extractions','claim_processing_logs')
                    )
                    AND EXISTS (SELECT 1 FROM claims_private.binding() b WHERE b.purpose=%s)
                FROM pg_roles r WHERE r.rolname=current_user AND session_user=current_user
            """, (purpose,))
            if cursor.fetchone() != (True,):
                raise ClaimsUnavailable("Claims runtime role rejected.")
            if purpose == "reader":
                cursor.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        conn.commit()

    return engine


@contextmanager
def claims_transaction(engine, principal, *, job=None):
    if not isinstance(principal, Principal) or job is not None and job not in principal.jobs:
        raise PermissionError("Claims context rejected.")
    try:
        with sessionmaker(bind=engine, autoflush=False, expire_on_commit=False).begin() as session:
            session.execute(text("""
                SELECT set_config('claims.tenant', :tenant, true), set_config('claims.actor', :actor, true),
                       set_config('claims.job', :job, true)
            """), {"tenant": str(principal.tenant), "actor": str(principal.actor), "job": str(job) if job else ""})
            if not session.execute(text("SELECT claims_private.authorized_context()")).scalar_one():
                raise PermissionError("Claims context rejected.")
            yield session
    except SQLAlchemyError:
        raise ClaimsUnavailable("Claims database operation failed.") from None

