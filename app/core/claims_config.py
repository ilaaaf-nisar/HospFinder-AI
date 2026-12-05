"""Explicit claims connection settings. This module never binds a production session."""
from dataclasses import dataclass, field
import re

from sqlalchemy.engine import URL

from app.database.targets import database_target

PREVIEW = "hospital_ai_claims_preview"
TEST_TARGET = re.compile(r"hospital_ai_claims_it_[0-9a-f]{12}\Z")
ROLE = re.compile(r"claims_[a-z0-9_]{1,54}\Z")


def require_claims_target(name, *, test_only=False):
    reserved = {database_target(mode) for mode in ("production", "synthetic", "real-data-preview")}
    if not isinstance(name, str) or name in reserved or (
        not TEST_TARGET.fullmatch(name) if test_only else name != PREVIEW
    ):
        raise ValueError("Explicit isolated claims target required.")
    return name


@dataclass(frozen=True)
class ClaimsConnection:
    database: str
    host: str
    port: int
    user: str
    password: str = field(repr=False)
    test_only: bool = False

    def __post_init__(self):
        require_claims_target(self.database, test_only=self.test_only)
        if not self.host or not 1 <= self.port <= 65535 or not ROLE.fullmatch(self.user) or not self.password:
            raise ValueError("Incomplete claims credentials.")

    def url(self):
        return URL.create("postgresql+psycopg", username=self.user, password=self.password,
                          host=self.host, port=self.port, database=self.database)
