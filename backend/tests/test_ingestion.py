"""Tests for the ingestion pipeline: loading, parsing, chunking, embedding, indexing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.conftest import EMBEDDING_DIM, deterministic_vector


class TestLoader:
    """File discovery and format detection."""

    def test_detects_every_supported_format(self, sample_documents: dict[str, Path]) -> None:
        from app.ingestion.loader import FileFormat, detect_format

        assert detect_format(sample_documents["txt"]) is FileFormat.TXT
        assert detect_format(sample_documents["md"]) is FileFormat.MARKDOWN
        assert detect_format(sample_documents["json"]) is FileFormat.JSON
        assert detect_format(sample_documents["csv"]) is FileFormat.CSV

    def test_unsupported_extension_raises(self, tmp_path: Path) -> None:
        from app.ingestion.loader import UnsupportedFormatError, detect_format

        odd = tmp_path / "archive.xyz"
        odd.write_text("data", encoding="utf-8")

        with pytest.raises(UnsupportedFormatError):
            detect_format(odd)

    def test_load_file_populates_raw_document(self, sample_documents: dict[str, Path]) -> None:
        from app.ingestion.loader import load_file

        raw = load_file(sample_documents["txt"])

        assert raw.document_id
        assert "30 days" in raw.decode()

    def test_document_id_is_content_stable(self, sample_documents: dict[str, Path]) -> None:
        from app.ingestion.loader import load_file

        first = load_file(sample_documents["txt"])
        second = load_file(sample_documents["txt"])

        assert first.document_id == second.document_id

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        from app.ingestion.loader import DocumentLoadError

        with pytest.raises((DocumentLoadError, FileNotFoundError)):
            from app.ingestion.loader import load_file

            load_file(tmp_path / "absent.txt")

    def test_directory_discovery_finds_all_files(
        self, sample_documents: dict[str, Path]
    ) -> None:
        from app.ingestion.loader import discover_files

        found = list(discover_files(sample_documents["root"]))

        assert len(found) == 4

    def test_metadata_records_provenance(self, sample_documents: dict[str, Path]) -> None:
        from app.ingestion.loader import load_file

        metadata = load_file(sample_documents["md"]).to_metadata()

        assert metadata.get("source_uri") or metadata.get("filename")


class TestParser:
    """Format-specific parsing into normalised documents."""

    def test_parses_plain_text(self, sample_documents: dict[str, Path]) -> None:
        from app.ingestion.loader import load_file
        from app.ingestion.parser import parse_document

        parsed = parse_document(load_file(sample_documents["txt"]))

        assert len(parsed) == 1
        assert "refund" in parsed[0].text.lower()

    def test_parses_markdown_headings(self, sample_documents: dict[str, Path]) -> None:
        from app.ingestion.loader import load_file
        from app.ingestion.parser import parse_document

        parsed = parse_document(load_file(sample_documents["md"]))

        assert any("warehouse" in doc.text.lower() for doc in parsed)

    def test_json_yields_one_document_per_record(
        self, sample_documents: dict[str, Path]
    ) -> None:
        from app.ingestion.loader import load_file
        from app.ingestion.parser import parse_document

        parsed = parse_document(load_file(sample_documents["json"]))

        assert len(parsed) == 2

    def test_json_preserves_scalar_metadata(self, sample_documents: dict[str, Path]) -> None:
        from app.ingestion.loader import load_file
        from app.ingestion.parser import parse_document

        parsed = parse_document(load_file(sample_documents["json"]))
        skus = {doc.metadata.get("sku") for doc in parsed}

        assert "ELC-1001" in skus

    def test_csv_yields_one_document_per_row(self, sample_documents: dict[str, Path]) -> None:
        from app.ingestion.loader import load_file
        from app.ingestion.parser import parse_document

        parsed = parse_document(load_file(sample_documents["csv"]))

        assert len(parsed) == 2

    def test_normalize_text_collapses_whitespace(self) -> None:
        from app.ingestion.parser import normalize_text

        assert normalize_text("a   b\n\n\n\nc  ") == normalize_text("a b\n\nc")


class TestChunker:
    """Recursive splitting must honour the configured size and overlap."""

    def test_defaults_match_specification(self) -> None:
        from app.ingestion.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE

        assert DEFAULT_CHUNK_SIZE == 800
        assert DEFAULT_CHUNK_OVERLAP == 150

    def test_settings_agree_with_chunker_defaults(self, settings: Any) -> None:
        assert settings.CHUNK_SIZE == 800
        assert settings.CHUNK_OVERLAP == 150

    def test_long_text_is_split(self) -> None:
        from app.ingestion.chunker import chunk_text

        text = " ".join(f"sentence number {i} about warehouse operations." for i in range(400))
        chunks = chunk_text(text, document_id="doc-long")

        assert len(chunks) > 1

    def test_chunks_respect_size_budget(self) -> None:
        from app.ingestion.chunker import DEFAULT_CHUNK_SIZE, chunk_text

        text = " ".join(f"token{i}" for i in range(3_000))
        chunks = chunk_text(text, document_id="doc-budget")

        assert all(len(chunk.content) <= DEFAULT_CHUNK_SIZE * 1.3 for chunk in chunks)

    def test_short_text_stays_whole(self) -> None:
        from app.ingestion.chunker import chunk_text

        chunks = chunk_text("A short returns policy statement.", document_id="doc-short")

        assert len(chunks) == 1

    def test_chunk_ids_are_unique_and_ordered(self) -> None:
        from app.ingestion.chunker import chunk_text

        text = " ".join(f"word{i}" for i in range(2_000))
        chunks = chunk_text(text, document_id="doc-ids")
        ids = [chunk.chunk_id for chunk in chunks]

        assert len(ids) == len(set(ids))
        assert ids == sorted(ids)

    def test_metadata_is_propagated_to_chunks(self) -> None:
        from app.ingestion.chunker import chunk_text

        chunks = chunk_text(
            "Warehouse receiving procedure for inbound pallets.",
            document_id="doc-meta",
            metadata={"department": "logistics", "warehouse": "WH-MUMBAI-01"},
        )

        assert chunks[0].metadata["department"] == "logistics"

    def test_deduplicate_removes_identical_chunks(self) -> None:
        from app.ingestion.chunker import chunk_text, deduplicate_chunks

        chunks = chunk_text("Identical body text.", document_id="doc-a")
        chunks += chunk_text("Identical body text.", document_id="doc-b")

        assert len(deduplicate_chunks(chunks)) < len(chunks)

    def test_empty_text_produces_no_chunks(self) -> None:
        from app.ingestion.chunker import chunk_text

        assert chunk_text("   ", document_id="doc-empty") == []


class TestEmbeddings:
    """Embedding generation, using the deterministic stand-in model."""

    def test_query_and_document_dimensions_agree(self, fake_embedder: Any) -> None:
        query_vector = fake_embedder.embed_query("returns policy")
        doc_vectors = fake_embedder.embed_documents(["returns policy", "warehouse manual"])

        assert len(query_vector) == EMBEDDING_DIM
        assert all(len(vector) == EMBEDDING_DIM for vector in doc_vectors)

    def test_embeddings_are_deterministic(self, fake_embedder: Any) -> None:
        assert fake_embedder.embed_query("same text") == fake_embedder.embed_query("same text")

    def test_different_text_yields_different_vectors(self, fake_embedder: Any) -> None:
        assert fake_embedder.embed_query("alpha") != fake_embedder.embed_query("beta")

    def test_cosine_similarity_is_bounded(self) -> None:
        from app.ingestion.embeddings import cosine_similarity

        left = deterministic_vector("returns policy refund window")
        right = deterministic_vector("returns policy refund period")

        assert -1.0001 <= cosine_similarity(left, right) <= 1.0001

    def test_identical_vectors_are_maximally_similar(self) -> None:
        from app.ingestion.embeddings import cosine_similarity

        vector = deterministic_vector("identical")

        assert cosine_similarity(vector, vector) == pytest.approx(1.0, abs=1e-6)

    def test_configured_model_name(self, settings: Any) -> None:
        assert settings.EMBEDDING_MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"


class TestIndexer:
    """Metadata sanitisation and the end-to-end ingest path."""

    def test_sanitize_flattens_lists(self) -> None:
        from app.ingestion.indexer import sanitize_metadata

        cleaned = sanitize_metadata({"tags": ["a", "b"], "title": "T"})

        assert isinstance(cleaned["tags"], str)

    def test_sanitize_drops_none_values(self) -> None:
        from app.ingestion.indexer import sanitize_metadata

        assert "missing" not in sanitize_metadata({"missing": None, "present": 1})

    def test_sanitize_keeps_only_scalars(self) -> None:
        from app.ingestion.indexer import sanitize_metadata

        cleaned = sanitize_metadata({"nested": {"a": 1}, "n": 3, "b": True, "s": "x"})

        assert all(isinstance(value, (str, int, float, bool)) for value in cleaned.values())

    def test_ingest_file_reports_indexed_chunks(
        self, sample_documents: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("chromadb")

        from app.ingestion import embeddings as embeddings_module
        from app.ingestion.indexer import ingest_file

        class _Embedder:
            def embed_documents(self, texts: Any) -> list[list[float]]:
                return [deterministic_vector(text) for text in texts]

            def embed_query(self, text: str) -> list[float]:
                return deterministic_vector(text)

        monkeypatch.setattr(embeddings_module, "get_embedder", lambda: _Embedder())

        stats = ingest_file(sample_documents["txt"])

        assert stats.as_dict()["chunks_indexed"] >= 1

    def test_collection_stats_shape(self) -> None:
        pytest.importorskip("chromadb")

        from app.ingestion.indexer import collection_stats

        stats = collection_stats()

        assert isinstance(stats, dict)
        assert "count" in stats or "name" in stats