"""Shared pytest fixtures for the NovaCart Intelligence test suite.

The suite never contacts Gemini, never downloads a Sentence Transformer and
never writes to the developer's real Chroma directory. Heavy dependencies are
replaced with deterministic fakes installed into ``sys.modules`` *before* the
application packages are imported, and every test runs against an isolated
temporary persistence directory.
"""

from __future__ import annotations

import hashlib
import os
import sys
import types
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EMBEDDING_DIM = 32
TEST_USERNAME = "admin"
TEST_PASSWORD = "password123"


# --------------------------------------------------------------------- #
# Environment — must be set before app.core.config is imported
# --------------------------------------------------------------------- #
def _configure_environment(tmp_root: Path) -> None:
    os.environ.update(
        {
            "ENVIRONMENT": "test",
            "DEBUG": "false",
            "LOG_LEVEL": "WARNING",
            "SECRET_KEY": "test-secret-key-that-is-definitely-long-enough-1234567890",
            "JWT_SECRET_KEY": "test-secret-key-that-is-definitely-long-enough-1234567890",
            "ACCESS_TOKEN_EXPIRE_MINUTES": "30",
            "GOOGLE_API_KEY": "test-gemini-api-key",
            "GEMINI_API_KEY": "test-gemini-api-key",
            "CHROMA_PERSIST_DIRECTORY": str(tmp_root / "chroma"),
            "CHROMA_COLLECTION_NAME": "novacart_test",
            "PASSWORD_BCRYPT_ROUNDS": "4",
        }
    )


_SESSION_TMP = Path(
    os.environ.setdefault("PYTEST_TMP_ROOT", str(PROJECT_ROOT / ".pytest_novacart"))
)
_SESSION_TMP.mkdir(parents=True, exist_ok=True)
_configure_environment(_SESSION_TMP)


# --------------------------------------------------------------------- #
# Deterministic fake embeddings
# --------------------------------------------------------------------- #
def deterministic_vector(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Hash a string into a stable unit-norm vector.

    Identical text always yields an identical vector and lexically similar text
    yields correlated vectors, which is enough to exercise ranking logic.
    """
    digest = hashlib.sha256(text.lower().strip().encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] + i) % 255) / 255.0 - 0.5 for i in range(dim)]

    for index, token in enumerate(sorted(set(text.lower().split()))[:dim]):
        bucket = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dim
        raw[bucket] += 1.0

    norm = sum(value * value for value in raw) ** 0.5 or 1.0
    return [value / norm for value in raw]


class FakeSentenceTransformer:
    """Stand-in for ``sentence_transformers.SentenceTransformer``."""

    def __init__(self, model_name: str, *args: Any, **kwargs: Any) -> None:
        self.model_name = model_name

    def get_sentence_embedding_dimension(self) -> int:
        return EMBEDDING_DIM

    def encode(self, sentences: Any, **kwargs: Any) -> list[list[float]] | list[float]:
        if isinstance(sentences, str):
            return deterministic_vector(sentences)
        return [deterministic_vector(str(item)) for item in sentences]


class FakeCrossEncoder:
    """Stand-in for ``sentence_transformers.CrossEncoder``."""

    def __init__(self, model_name: str, *args: Any, **kwargs: Any) -> None:
        self.model_name = model_name

    def predict(self, pairs: Sequence[tuple[str, str]], **kwargs: Any) -> list[float]:
        return [float(len(set(q.lower().split()) & set(d.lower().split()))) for q, d in pairs]


def _install_sentence_transformers_stub() -> None:
    if "sentence_transformers" in sys.modules:
        return
    try:  # Prefer the real package when it is installed.
        import sentence_transformers  # noqa: F401

        return
    except ImportError:
        pass

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    module.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    sys.modules["sentence_transformers"] = module


_install_sentence_transformers_stub()


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def settings() -> Any:
    from app.core.config import get_settings

    return get_settings()


@pytest.fixture(autouse=True)
def _isolated_chroma(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point every test at its own Chroma directory and clear cached singletons."""
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))

    from app.core.config import get_settings

    get_settings.cache_clear()
    _clear_singletons()
    yield
    _clear_singletons()
    get_settings.cache_clear()


def _clear_singletons() -> None:
    """Drop every ``lru_cache`` singleton so tests never share state."""
    targets = [
        ("app.ingestion.embeddings", ("get_embedder", "_load_model", "get_embedding_model")),
        ("app.ingestion.indexer", ("get_chroma_client",)),
        ("app.retrieval.vectorstore", ("get_vector_store",)),
        ("app.retrieval.retriever", ("get_retriever",)),
        ("app.reasoning.planner", ("get_planner_llm",)),
        ("app.reasoning.reasoning", ("get_answer_llm", "get_reasoning_engine")),
        ("app.auth.dependencies", ("get_user_store",)),
    ]
    for module_name, names in targets:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for name in names:
            candidate = getattr(module, name, None)
            clear = getattr(candidate, "cache_clear", None)
            if callable(clear):
                clear()


@pytest.fixture()
def fake_embedder() -> Any:
    """A LangChain-compatible embedder backed by deterministic hashing."""

    class _Embedder:
        def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [deterministic_vector(text) for text in texts]

        def embed_query(self, text: str) -> list[float]:
            return deterministic_vector(text)

    return _Embedder()


@pytest.fixture()
def sample_documents(tmp_path: Path) -> dict[str, Path]:
    """A small corpus covering every supported input format."""
    root = tmp_path / "corpus"
    root.mkdir()

    txt = root / "returns_policy.txt"
    txt.write_text(
        "NovaCart Returns Policy\n"
        "Customers may return any item within 30 days of delivery for a full refund. "
        "Items must be unused and in original packaging. Perishable goods are excluded "
        "from the returns policy and are non-refundable.\n",
        encoding="utf-8",
    )

    md = root / "warehouse_manual.md"
    md.write_text(
        "# Warehouse Operations\n\n"
        "## Receiving\n"
        "All inbound pallets at warehouse WH-MUMBAI-01 must be scanned within 4 hours "
        "of arrival. Supplier Aurora Labs delivers on Tuesdays.\n\n"
        "## Dispatch\n"
        "Orders are picked in wave batches every 2 hours.\n",
        encoding="utf-8",
    )

    json_file = root / "products.json"
    json_file.write_text(
        '[{"sku": "ELC-1001", "title": "Aurora Noise Cancelling Headphones", '
        '"department": "electronics", "supplier": "aurora labs", "price": 12999.0, '
        '"description": "Over-ear wireless headphones with 30 hour battery life."},'
        '{"sku": "ELC-1002", "title": "Aurora Studio Earbuds", '
        '"department": "electronics", "supplier": "aurora labs", "price": 6499.0, '
        '"description": "In-ear wireless earbuds with 8 hour battery life."}]',
        encoding="utf-8",
    )

    csv_file = root / "suppliers.csv"
    csv_file.write_text(
        "supplier,department,lead_time_days,warehouse\n"
        "aurora labs,electronics,7,WH-MUMBAI-01\n"
        "northwind textiles,apparel,14,WH-DELHI-02\n",
        encoding="utf-8",
    )

    return {"root": root, "txt": txt, "md": md, "json": json_file, "csv": csv_file}


@pytest.fixture()
def app_instance() -> Any:
    from app.main import create_app

    return create_app()


@pytest.fixture()
def client(app_instance: Any) -> Iterator[Any]:
    from fastapi.testclient import TestClient

    with TestClient(app_instance) as test_client:
        yield test_client


@pytest.fixture()
def access_token(client: Any, settings: Any) -> str:
    response = client.post(
        f"{settings.API_V1_PREFIX}/auth/login",
        data={"username": TEST_USERNAME, "password": TEST_PASSWORD},
    )
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


@pytest.fixture()
def auth_headers(access_token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {access_token}"}