"""Mode-specific database names. The legacy DB_NAME is for migrations only."""

from app.core.config import settings


def database_target(mode):
    names = {
        "production": settings.db_production_name,
        "synthetic": settings.db_synthetic_name,
        "real-data-preview": settings.db_real_preview_name,
    }
    reserved = {"hospital_ai": "production", "hospital_ai_test": "synthetic",
                "hospital_ai_real_preview": "real-data-preview"}
    if (len({name.casefold() for name in names.values()}) != len(names)
            or any(not name.strip() or name != name.strip() or len(name.encode("utf-8")) > 63
                   or name.casefold() in ("postgres", "template0", "template1")
                   or reserved.get(name.casefold(), owner) != owner for owner, name in names.items())):
        raise ValueError("Database mode targets must be distinct, nonempty, and respect reserved database names.")
    aliases = {"test": "synthetic", "demo": "synthetic"}
    mode = aliases.get(mode, mode)
    if mode not in names:
        raise ValueError("Unknown database retrieval mode.")
    return names[mode]


def require_database_target(mode, name):
    expected = database_target(mode)
    if name != expected:
        raise ValueError(f"Explicitly select {expected} for {mode} operations.")
    return expected
