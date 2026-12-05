
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
DATABASE_PROCESS_OVERRIDES = frozenset(
    key for key in ("DB_NAME", "DB_PRODUCTION_NAME", "DB_SYNTHETIC_NAME",
                    "DB_REAL_PREVIEW_NAME", "HOSPITAL_AI_INTEGRATION_DB") if key in os.environ
)

load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:

    # Application
    app_name: str = os.getenv(
        "APP_NAME", "AI_HOSPITAL_PROJECT"
    )
    app_env: str = os.getenv("APP_ENV", "development")

    debug: bool = (
        os.getenv("DEBUG", "false").lower() == "true"
    )

    # Database
    db_host: str = os.getenv("DB_HOST", "localhost")
    db_port: int = int(os.getenv("DB_PORT", "5432"))
    db_name: str = os.getenv("DB_NAME", "hospital_ai")
    db_production_name: str = os.getenv("DB_PRODUCTION_NAME", "hospital_ai")
    db_synthetic_name: str = os.getenv("DB_SYNTHETIC_NAME", "hospital_ai_deployment")
    db_real_preview_name: str = os.getenv("DB_REAL_PREVIEW_NAME", "hospital_ai_real_preview")
    db_user: str = os.getenv("DB_USER", "postgres")
    db_password: str = os.getenv("DB_PASSWORD", "")

    llm_provider: str = os.getenv("LLM_PROVIDER", "deterministic")
    llm_fallback_provider: str = os.getenv("LLM_FALLBACK_PROVIDER", "deterministic")
    gemini_api_key: str = field(default=os.getenv("GEMINI_API_KEY", ""), repr=False)
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_reasoning_model: str = os.getenv("GEMINI_REASONING_MODEL", "gemini-3.8-flash")
    gemini_maps_model: str = os.getenv("GEMINI_MAPS_MODEL", "gemini-3.8-flash")
    gemini_maps_thinking_level: str = os.getenv("GEMINI_MAPS_THINKING_LEVEL", "").strip().lower()
    gemini_maps_enabled: bool = os.getenv("GEMINI_MAPS_ENABLED", "false").lower() == "true"
    gemini_timeout_seconds: float = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "25"))
    gemini_max_retries: int = int(os.getenv("GEMINI_MAX_RETRIES", "1"))
    gemini_temperature: float = float(os.getenv("GEMINI_TEMPERATURE", "0"))

    # Embedding
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "intfloat/multilingual-e5-base"
    )

    embedding_dimension: int = int(
        os.getenv("EMBEDDING_DIMENSION", "768")
    )

    # API
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8000"))

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
