"""Connection guard shared by the isolated fixture loader and test migrations."""

from app.database.targets import database_target, require_database_target


TEST_DATABASE = database_target("synthetic")


def require_test_database(name):
    require_database_target("synthetic", name)


def require_deployment_database(name):
    require_test_database(name)
    if name.casefold() in {"hospital_ai", "hospital_ai_test", "hospital_ai_real_preview"}:
        raise ValueError("Provisioning requires a new deployment-specific database.")


def check_connected_database(actual, expected):
    if actual != expected:
        raise RuntimeError(f"Connected database does not match authorized target {expected}.")


def safe_database_error(error):
    """Summarize database failures without printing URLs, SQL parameters or secrets."""
    original = getattr(error, "orig", error)
    state = getattr(original, "sqlstate", None)
    # libpq startup errors may omit SQLSTATE before a connection is established.
    if state is None and "database " in str(original).lower() and "does not exist" in str(original).lower():
        state = "3D000"
    messages = {
        "42501": "Insufficient database privileges for the requested operation",
        "3D000": "The requested database does not exist",
        "42703": "A required database column is missing",
        "42P01": "Required table is missing. Initialize the test database with migrations",
        "0A000": "A required database feature or extension is unavailable",
        "28P01": "Database authentication failed",
        "23505": "A database uniqueness constraint was violated",
        "23503": "A database foreign key constraint was violated",
    }
    if state:
        return f"{messages.get(state, 'Database operation failed')} (SQLSTATE {state})."
    return f"Database operation failed ({type(original).__name__})."

