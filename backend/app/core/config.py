"""Application configuration for NovaCart Intelligence.

All settings are sourced from environment variables / .env and validated
via Pydantic Settings. Import the cached ``get_settings()`` accessor
rather than instantiating ``Settings`` directly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    computed_field,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Strongly typed, environment-driven application settings."""

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local"),
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
    )

    # ------------------------------------------------------------------ #
    # Application
    # ------------------------------------------------------------------ #
    APP_NAME: str = "NovaCart Intelligence"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "Enterprise retail intelligence platform combining retrieval-augmented "
        "generation, semantic product search and conversational analytics."
    )
    ENVIRONMENT: Literal["local", "development", "staging", "production"] = "local"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"
    HOST: str = "0.0.0.0"
    PORT: Annotated[int, Field(ge=1, le=65_535)] = 8000
    WORKERS: Annotated[int, Field(ge=1, le=64)] = 1
    REQUEST_TIMEOUT_SECONDS: Annotated[float, Field(gt=0)] = 60.0

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    LOG_FORMAT: Literal["json", "console"] = "json"
    LOG_FILE: Path | None = None

    # ------------------------------------------------------------------ #
    # Security / JWT
    # ------------------------------------------------------------------ #
    JWT_SECRET_KEY: SecretStr = Field(
        ...,
        validation_alias=AliasChoices("JWT_SECRET_KEY", "SECRET_KEY"),
        description="HMAC signing key for access and refresh tokens.",
    )
    JWT_ALGORITHM: Literal["HS256", "HS384", "HS512"] = "HS256"
    JWT_ISSUER: str = "novacart-intelligence"
    JWT_AUDIENCE: str = "novacart-clients"
    ACCESS_TOKEN_EXPIRE_MINUTES: Annotated[int, Field(ge=1, le=1_440)] = 30
    REFRESH_TOKEN_EXPIRE_MINUTES: Annotated[int, Field(ge=1, le=129_600)] = 10_080
    JWT_LEEWAY_SECONDS: Annotated[int, Field(ge=0, le=300)] = 10
    PASSWORD_BCRYPT_ROUNDS: Annotated[int, Field(ge=4, le=18)] = 12

    # ------------------------------------------------------------------ #
    # CORS
    # ------------------------------------------------------------------ #
    CORS_ALLOW_ORIGINS: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    CORS_ALLOW_CREDENTIALS: bool = True
    CORS_ALLOW_METHODS: list[str] = Field(default_factory=lambda: ["*"])
    CORS_ALLOW_HEADERS: list[str] = Field(default_factory=lambda: ["*"])
    TRUSTED_HOSTS: list[str] = Field(default_factory=lambda: ["*"])

    # ------------------------------------------------------------------ #
    # Google Gemini / LangChain
    # ------------------------------------------------------------------ #
    GOOGLE_API_KEY: SecretStr = Field(
        ...,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        description="Google Generative AI (Gemini) API key.",
    )
    GEMINI_MODEL: str = "gemini-1.5-flash"
    GEMINI_TEMPERATURE: Annotated[float, Field(ge=0.0, le=2.0)] = 0.2
    GEMINI_MAX_OUTPUT_TOKENS: Annotated[int, Field(ge=64, le=32_768)] = 2_048
    GEMINI_TIMEOUT_SECONDS: Annotated[float, Field(gt=0)] = 45.0
    GEMINI_MAX_RETRIES: Annotated[int, Field(ge=0, le=10)] = 3
    LANGCHAIN_VERBOSE: bool = False

    # ------------------------------------------------------------------ #
    # Embeddings / Vector store
    # ------------------------------------------------------------------ #
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DEVICE: Literal["cpu", "cuda", "mps"] = "cpu"
    EMBEDDING_BATCH_SIZE: Annotated[int, Field(ge=1, le=512)] = 32
    EMBEDDING_NORMALIZE: bool = True

    CHROMA_PERSIST_DIRECTORY: Path = PROJECT_ROOT / "data" / "chroma"
    CHROMA_COLLECTION_NAME: str = "novacart_catalog"
    CHROMA_DISTANCE_FUNCTION: Literal["cosine", "l2", "ip"] = "cosine"
    RETRIEVER_TOP_K: Annotated[int, Field(ge=1, le=100)] = 5
    RETRIEVER_SCORE_THRESHOLD: Annotated[float, Field(ge=0.0, le=1.0)] = 0.25
    CHUNK_SIZE: Annotated[int, Field(ge=128, le=8_192)] = 1_000
    CHUNK_OVERLAP: Annotated[int, Field(ge=0, le=2_048)] = 150

    # ------------------------------------------------------------------ #
    # Rate limiting
    # ------------------------------------------------------------------ #
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS: Annotated[int, Field(ge=1)] = 120
    RATE_LIMIT_WINDOW_SECONDS: Annotated[int, Field(ge=1)] = 60

    # ------------------------------------------------------------------ #
    # Validators
    # ------------------------------------------------------------------ #
    @field_validator(
        "CORS_ALLOW_ORIGINS",
        "CORS_ALLOW_METHODS",
        "CORS_ALLOW_HEADERS",
        "TRUSTED_HOSTS",
        mode="before",
    )
    @classmethod
    def _split_comma_separated(cls, value: object) -> object:
        """Allow ``A,B,C`` strings in addition to JSON arrays."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                return stripped
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return value

    @field_validator("JWT_SECRET_KEY")
    @classmethod
    def _validate_secret_strength(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET_KEY must be at least 32 characters long")
        return value

    @field_validator("CHROMA_PERSIST_DIRECTORY")
    @classmethod
    def _ensure_directory(cls, value: Path) -> Path:
        path = value.expanduser()
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------ #
    # Derived properties
    # ------------------------------------------------------------------ #
    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def docs_url(self) -> str | None:
        return None if self.is_production else "/docs"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def redoc_url(self) -> str | None:
        return None if self.is_production else "/redoc"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def openapi_url(self) -> str | None:
        return None if self.is_production else f"{self.API_V1_PREFIX}/openapi.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide, cached settings instance."""
    return Settings()  # type: ignore[call-arg]


settings: Settings = get_settings()

__all__ = ["PROJECT_ROOT", "Settings", "get_settings", "settings"]