
import os

from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from sqlalchemy import event

from pgvector.psycopg import register_vector

from app.core.config import settings
from app.database.targets import database_target, require_database_target
from app.database.test_target import check_connected_database


# Validate database credentials
if not settings.db_password and os.getenv("AI_HOSPITAL_REQUIRE_DB") == "1":
    raise RuntimeError(
        "DB_PASSWORD is missing from the .env file."
    )


# Construct database connection URL
DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=settings.db_user,
    password=settings.db_password,
    host=settings.db_host,
    port=settings.db_port,
    database=database_target("production"),
)


def make_engine(url, *, expected_database=None, vector=True, read_only=False):
    db_engine = create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        pool_timeout=30,
        pool_recycle=1800,
        echo=False,
        hide_parameters=True,
        connect_args={"connect_timeout": 10, "sslmode": os.getenv("DB_SSLMODE", "prefer")},
    )

    @event.listens_for(db_engine, "connect")
    def register_pgvector(dbapi_connection, connection_record):
        if expected_database is not None:
            with dbapi_connection.cursor() as cursor:
                cursor.execute("SELECT current_database()")
                check_connected_database(cursor.fetchone()[0], expected_database)
                if read_only:
                    cursor.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
            dbapi_connection.commit()
        if vector:
            register_vector(dbapi_connection)

    return db_engine


def create_mode_engine(mode, *, database=None):
    target = database_target(mode) if database is None else require_database_target(mode, database)
    preview = mode == "real-data-preview"
    return make_engine(DATABASE_URL.set(database=target), expected_database=target,
                       vector=not preview, read_only=preview)


def create_test_engine(database):
    require_database_target("synthetic", database)
    return create_mode_engine("synthetic", database=database)


def make_session_factory(engine):
    return sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def create_mode_session_factory(mode, *, database=None):
    return make_session_factory(create_mode_engine(mode, database=database))


engine = create_mode_engine("production")
SessionLocal = make_session_factory(engine)


# Base class for ORM models
class Base(DeclarativeBase):
    pass


# Database dependency
def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()

