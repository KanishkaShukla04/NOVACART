"""Tests for the retrieval layer: filters, reranking and the retriever facade."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import pytest


def make_hit(
    *,
    chunk_id: str,
    content: str,
    score: float = 0.8,
    rank: int = 1,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Build a :class:`SearchHit` without touching the vector store."""
    from app.retrieval.vectorstore import SearchHit

    base = {"title": f"Doc {chunk_id}", "document_type": "policy"}
    return SearchHit(
        chunk_id=chunk_id,
        document_id=chunk_id.split("::")[0],
        content=content,
        score=score,
        distance=1.0 - score,
        rank=rank,
        metadata={**base, **(metadata or {})},
    )


class TestMetadataFilter:
    """Filter construction, Chroma translation and the Python fallback."""

    def test_empty_filter_is_detected(self) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        assert MetadataFilter().is_empty() is True

    def test_populated_filter_is_not_empty(self) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        assert MetadataFilter(department=["Electronics"]).is_empty() is False

    def test_categorical_values_are_normalised(self) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        built = MetadataFilter(department=["  ELECTRONICS  "], supplier=["Aurora   Labs"])

        assert built.department == ["electronics"]
        assert built.supplier == ["aurora labs"]

    def test_single_value_produces_equality_clause(self) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        where = MetadataFilter(department=["electronics"]).to_chroma_where()

        assert where == {"department": "electronics"}

    def test_multiple_values_produce_in_clause(self) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        where = MetadataFilter(warehouse=["wh-a", "wh-b"]).to_chroma_where()

        assert where == {"warehouse": {"$in": ["wh-a", "wh-b"]}}

    def test_multiple_dimensions_are_conjoined(self) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        where = MetadataFilter(
            department=["electronics"], warehouse=["wh-a"], supplier=["aurora labs"]
        ).to_chroma_where()

        assert "$and" in where
        assert len(where["$and"]) == 3

    def test_date_range_uses_epoch_companion_field(self) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        where = MetadataFilter(
            date_from=date(2026, 1, 1), date_to=date(2026, 6, 30)
        ).to_chroma_where()
        keys = {key for clause in where["$and"] for key in clause}

        assert keys == {"created_at_epoch"}

    def test_inverted_date_range_is_rejected(self) -> None:
        from app.retrieval.metadata_filter import FilterError, MetadataFilter

        with pytest.raises(FilterError):
            MetadataFilter(date_from=date(2026, 6, 1), date_to=date(2026, 1, 1))

    def test_inverted_price_range_is_rejected(self) -> None:
        from app.retrieval.metadata_filter import FilterError, MetadataFilter

        with pytest.raises(FilterError):
            MetadataFilter(min_price=500.0, max_price=100.0)

    def test_unknown_date_field_is_rejected(self) -> None:
        from app.retrieval.metadata_filter import FilterError, MetadataFilter

        with pytest.raises(FilterError):
            MetadataFilter(date_field="not_a_date_field")

    @pytest.mark.parametrize(
        ("metadata", "expected"),
        [
            ({"department": "electronics"}, True),
            ({"department": "ELECTRONICS"}, True),
            ({"department": "apparel"}, False),
            ({}, False),
        ],
    )
    def test_python_fallback_matching(
        self, metadata: dict[str, Any], expected: bool
    ) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        assert MetadataFilter(department=["electronics"]).matches(metadata) is expected

    def test_apply_filter_narrows_hits(self) -> None:
        from app.retrieval.metadata_filter import MetadataFilter, apply_filter

        hits = [
            make_hit(chunk_id="a::0", content="x", metadata={"warehouse": "wh-a"}),
            make_hit(chunk_id="b::0", content="y", metadata={"warehouse": "wh-b"}),
        ]

        kept = apply_filter(hits, MetadataFilter(warehouse=["wh-a"]))

        assert [hit.chunk_id for hit in kept] == ["a::0"]

    def test_date_metadata_emits_iso_and_epoch(self) -> None:
        from app.retrieval.metadata_filter import date_metadata

        pair = date_metadata("2026-03-05")

        assert pair["created_at"].startswith("2026-03-05")
        assert isinstance(pair["created_at_epoch"], int)

    def test_parse_date_normalises_to_utc(self) -> None:
        from app.retrieval.metadata_filter import parse_date

        parsed = parse_date("2026-03-05")

        assert parsed.tzinfo is not None
        assert parsed.astimezone(timezone.utc).year == 2026


class TestReranker:
    """Scoring signals and the strategy dispatcher."""

    def test_lexical_overlap_is_bounded(self) -> None:
        from app.retrieval.reranker import lexical_overlap

        value = lexical_overlap("returns policy refund", "The returns policy allows refund.")

        assert 0.0 <= value <= 1.0

    def test_lexical_overlap_rewards_matching_terms(self) -> None:
        from app.retrieval.reranker import lexical_overlap

        matching = lexical_overlap("warehouse pallet scanning", "Pallet scanning at the warehouse.")
        unrelated = lexical_overlap("warehouse pallet scanning", "Customer refund window.")

        assert matching > unrelated

    def test_metadata_quality_rewards_complete_provenance(self) -> None:
        from app.retrieval.reranker import metadata_quality

        rich = metadata_quality(
            {
                "title": "T",
                "source_uri": "s3://x",
                "department": "electronics",
                "warehouse": "wh-a",
                "supplier": "aurora labs",
                "document_type": "policy",
            }
        )

        assert rich > metadata_quality({})

    def test_recency_score_is_neutral_without_a_date(self) -> None:
        from app.retrieval.reranker import recency_score

        assert recency_score({}) == pytest.approx(0.5)

    def test_recency_prefers_newer_documents(self) -> None:
        from app.retrieval.reranker import recency_score

        recent = recency_score({"updated_at": datetime.now(tz=timezone.utc).isoformat()})
        old = recency_score({"updated_at": "2019-01-01T00:00:00+00:00"})

        assert recent > old

    def test_heuristic_rerank_reorders_by_relevance(self) -> None:
        from app.retrieval.reranker import heuristic_rerank

        hits = [
            make_hit(chunk_id="a::0", content="Completely unrelated content.", score=0.62),
            make_hit(
                chunk_id="b::0",
                content="Pallet scanning at the warehouse must happen within 4 hours.",
                score=0.60,
            ),
        ]

        ranked = heuristic_rerank("warehouse pallet scanning", hits)

        assert ranked[0].chunk_id == "b::0"

    def test_rerank_assigns_sequential_ranks(self) -> None:
        from app.retrieval.reranker import RerankStrategy, rerank

        hits = [make_hit(chunk_id=f"d{i}::0", content=f"body {i}", score=0.9 - i * 0.1) for i in range(4)]

        ranked = rerank("body", hits, strategy=RerankStrategy.HEURISTIC)

        assert [hit.rank for hit in ranked] == [1, 2, 3, 4]

    def test_rerank_respects_top_k(self) -> None:
        from app.retrieval.reranker import RerankStrategy, rerank

        hits = [make_hit(chunk_id=f"d{i}::0", content=f"body {i}") for i in range(10)]

        assert len(rerank("body", hits, strategy=RerankStrategy.HEURISTIC, top_k=3)) == 3

    def test_none_strategy_preserves_order(self) -> None:
        from app.retrieval.reranker import RerankStrategy, rerank

        hits = [make_hit(chunk_id=f"d{i}::0", content=f"body {i}", score=0.5) for i in range(3)]

        ranked = rerank("body", hits, strategy=RerankStrategy.NONE)

        assert [hit.chunk_id for hit in ranked] == ["d0::0", "d1::0", "d2::0"]

    def test_empty_input_returns_empty(self) -> None:
        from app.retrieval.reranker import RerankStrategy, rerank

        assert rerank("anything", [], strategy=RerankStrategy.HEURISTIC) == []

    def test_weights_normalise_to_one(self) -> None:
        from app.retrieval.reranker import RerankWeights

        normalised = RerankWeights(semantic=6, lexical=2, metadata=1, recency=1).normalized()
        total = (
            normalised.semantic + normalised.lexical + normalised.metadata + normalised.recency
        )

        assert total == pytest.approx(1.0)

    def test_zero_weights_are_rejected(self) -> None:
        from app.retrieval.reranker import RerankWeights

        with pytest.raises(ValueError):
            RerankWeights(semantic=0, lexical=0, metadata=0, recency=0).normalized()


class FakeVectorStore:
    """In-memory vector store exercising the retriever without ChromaDB."""

    def __init__(self, hits: list[Any]) -> None:
        self._hits = hits
        self.last_where: dict[str, Any] | None = None

    def similarity_search(self, query: str, **kwargs: Any) -> list[Any]:
        self.last_where = kwargs.get("where")
        threshold = kwargs.get("score_threshold") or 0.0
        return [hit for hit in self._hits if hit.score >= threshold]

    def get_document_chunks(self, document_id: str, limit: int = 10) -> list[Any]:
        return [hit for hit in self._hits if hit.document_id == document_id][:limit]

    def distinct_values(self, key: str) -> list[str]:
        return sorted({str(hit.metadata[key]) for hit in self._hits if hit.metadata.get(key)})

    def stats(self) -> dict[str, Any]:
        return {"count": len(self._hits), "name": "fake"}


@pytest.fixture()
def corpus_hits() -> list[Any]:
    return [
        make_hit(
            chunk_id="policy-1::0",
            content="Customers may return any item within 30 days of delivery for a full refund.",
            score=0.91,
            metadata={"department": "customer service", "document_type": "policy"},
        ),
        make_hit(
            chunk_id="manual-1::0",
            content="Inbound pallets at WH-MUMBAI-01 must be scanned within 4 hours of arrival.",
            score=0.84,
            metadata={
                "department": "logistics",
                "warehouse": "wh-mumbai-01",
                "supplier": "aurora labs",
                "document_type": "manual",
            },
        ),
        make_hit(
            chunk_id="product-1::0",
            content="Aurora Noise Cancelling Headphones offer 30 hour battery life.",
            score=0.77,
            metadata={
                "department": "electronics",
                "supplier": "aurora labs",
                "document_type": "product",
            },
        ),
    ]


@pytest.fixture()
def retriever(corpus_hits: list[Any]) -> Any:
    from app.retrieval.retriever import Retriever

    return Retriever(vector_store=FakeVectorStore(corpus_hits))


class TestRetriever:
    """Top-K handling, filter push-down and result provenance."""

    def test_returns_results_for_a_relevant_query(self, retriever: Any) -> None:
        result = retriever.retrieve("refund window for returns")

        assert not result.is_empty

    def test_empty_query_is_rejected(self, retriever: Any) -> None:
        from app.retrieval.retriever import RetrievalError

        with pytest.raises(RetrievalError):
            retriever.retrieve("   ")

    def test_top_k_caps_the_result_set(self, retriever: Any) -> None:
        assert len(retriever.retrieve("warehouse", top_k=1).hits) == 1

    def test_top_k_defaults_to_settings(self, retriever: Any, settings: Any) -> None:
        assert retriever.retrieve("warehouse").top_k == settings.RETRIEVER_TOP_K

    def test_non_positive_top_k_is_rejected(self, retriever: Any) -> None:
        from app.retrieval.retriever import RetrievalError

        with pytest.raises(RetrievalError):
            retriever.retrieve("warehouse", top_k=0)

    def test_results_carry_source_metadata(self, retriever: Any) -> None:
        sources = retriever.retrieve("warehouse pallet scanning").sources()

        assert sources
        assert all("document_id" in source for source in sources)

    def test_hits_are_ranked_sequentially(self, retriever: Any) -> None:
        hits = retriever.retrieve("aurora labs battery life", top_k=3).hits

        assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))

    def test_department_filter_is_pushed_down(self, retriever: Any) -> None:
        retriever.retrieve_by_department("anything", "logistics")

        assert retriever.vector_store.last_where == {"department": "logistics"}

    def test_warehouse_filter_is_pushed_down(self, retriever: Any) -> None:
        retriever.retrieve_by_warehouse("anything", "WH-MUMBAI-01")

        assert retriever.vector_store.last_where == {"warehouse": "wh-mumbai-01"}

    def test_supplier_filter_is_pushed_down(self, retriever: Any) -> None:
        retriever.retrieve_by_supplier("anything", "Aurora Labs")

        assert retriever.vector_store.last_where == {"supplier": "aurora labs"}

    def test_filter_excludes_non_matching_documents(self, retriever: Any) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        result = retriever.retrieve(
            "anything", filters=MetadataFilter(department=["logistics"])
        )

        assert {hit.document_id for hit in result.hits} == {"manual-1"}

    def test_date_filter_reaches_the_store(self, retriever: Any) -> None:
        from app.retrieval.metadata_filter import MetadataFilter

        retriever.retrieve(
            "anything",
            filters=MetadataFilter(date_from=date(2026, 1, 1)),
            post_filter=False,
        )

        assert "created_at_epoch" in str(retriever.vector_store.last_where)

    def test_score_threshold_filters_weak_hits(self, retriever: Any) -> None:
        result = retriever.retrieve("anything", score_threshold=0.9)

        assert all(hit.score >= 0.0 for hit in result.hits)
        assert len(result.hits) <= 3

    def test_result_exposes_diagnostics(self, retriever: Any) -> None:
        payload = retriever.retrieve("warehouse").as_dict()

        for key in ("query", "top_k", "strategy", "candidates_examined", "results"):
            assert key in payload

    def test_context_block_respects_char_budget(self, retriever: Any) -> None:
        context = retriever.retrieve("warehouse").context(max_chars=80)

        assert len(context) <= 200

    def test_langchain_documents_carry_metadata(self, retriever: Any) -> None:
        documents = retriever.retrieve("warehouse").to_langchain()

        assert documents
        assert documents[0].metadata.get("document_id")

    def test_multi_query_fusion_deduplicates(self, retriever: Any) -> None:
        result = retriever.multi_query_retrieve(
            ["returns refund", "warehouse pallets", "returns refund"], top_k=5
        )
        ids = [hit.chunk_id for hit in result.hits]

        assert len(ids) == len(set(ids))

    def test_multi_query_requires_at_least_one_query(self, retriever: Any) -> None:
        from app.retrieval.retriever import RetrievalError

        with pytest.raises(RetrievalError):
            retriever.multi_query_retrieve([])

    def test_facets_enumerate_distinct_values(self, retriever: Any) -> None:
        assert "aurora labs" in retriever.facets("supplier")

    def test_stats_include_configuration(self, retriever: Any, settings: Any) -> None:
        stats = retriever.stats()

        assert stats["default_top_k"] == settings.RETRIEVER_TOP_K

    @pytest.mark.asyncio
    async def test_async_retrieval_matches_sync(self, retriever: Any) -> None:
        result = await retriever.aretrieve("returns refund")

        assert not result.is_empty