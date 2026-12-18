"""Application configuration. All values can be overridden via environment variables or a .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    app_name: str = "Autonomous Data Intelligence Platform"
    # SQLite by default so the platform runs with zero infrastructure; set to a
    # postgresql+psycopg2:// URL for production.
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'platform.db').as_posix()}"
    data_dir: Path = BASE_DIR / "data"
    # Background tasks: if REDIS_URL is set, Celery is used, otherwise an in-process pool.
    redis_url: str | None = None
    # Auth
    secret_key: str = "change-me-in-production-please-32b"
    access_token_minutes: int = 60 * 12
    # Fernet key used to encrypt stored secrets (connection strings, API keys).
    # Derived from secret_key when empty.
    encryption_key: str | None = None
    # LLM providers
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    llm_provider: str = "auto"  # auto | openai | ollama | none
    # Sandbox limits
    sandbox_timeout_s: int = 30
    sandbox_memory_mb: int = 2048
    # MLflow (optional)
    mlflow_tracking_uri: str | None = None
    max_upload_mb: int = 500
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    for sub in ("datasets", "models", "reports", "sandbox"):
        (s.data_dir / sub).mkdir(parents=True, exist_ok=True)
    return s
