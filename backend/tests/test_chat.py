"""Tests for the JWT-protected chat endpoint and the reasoning engine behind it."""

from __future__ import annotations

from typing import Any

import pytest


# --------------------------------------------------------------------- #
# Test doubles
# --------------------------------------------------------------------- #
def build_bundle(
    *,
    query: str = "What is the returns window?",
    sufficient: bool = True,
    contradictions: bool = False,
) -> Any:
    """Construct an evidence bundle without touching Chroma or Gemini."""
    from app.reasoning.evidence import (
        ConfidenceLevel,
        Contradiction,
        ContradictionType,
        EvidenceBundle,
        EvidenceItem,
        build_citations,
    )

    if not sufficient:
        return EvidenceBundle(
            query=query,
            confidence_score=0.0,
            confidence_level=ConfidenceLevel.INSUFFICIENT,
            sufficient=False,
            candidates_considered=2,
            uncertainty_reason="The retrieved passages are only weakly related to the question.",
        )

    items = [
        EvidenceItem(
            chunk_id="policy-1::0000",
            document_id="policy-1",
            content="Customers may return any item within 30 days of delivery for a full refund.",
            score=0.91,
            rank=1,
            metadata={
                "title": "NovaCart Returns Policy",
                "document_type": "policy",
                "department": "customer service",
                "source_uri": "file:///corpus/returns_policy.txt",
            },
        ),
        EvidenceItem(
            chunk_id="faq-1::0000",
            document_id="faq-1",
            content="Refunds are issued to the original payment method within 5 business days.",
            score=0.78,
            rank=2,
            metadata={
                "title": "Returns FAQ",
                "document_type": "faq",
                "department": "customer service",
            },
        ),
    ]

    conflicts = (
        [
            Contradiction(
                type=ContradictionType.NUMERIC,
                left_chunk_id=items[0].chunk_id,
                right_chunk_id=items[1].chunk_id,
                left_citation=1,
                right_citation=2,
                description="Conflicting day values: [30.0] vs [14.0].",
                severity=0.53,
            )
        ]
        if contradictions
        else []
    )

    return EvidenceBundle(
        query=query,
        items=items,
        citations=build_citations(items),
        contradictions=conflicts,
        confidence_score=0.81,
        confidence_level=ConfidenceLevel.HIGH,
        sufficient=True,
        duplicates_removed=1,
        candidates_considered=7,
    )


class StubEngine:
    """Minimal stand-in for :class:`ReasoningEngine`."""

    def __init__(
        self,
        *,
        answer: str = "Items may be returned within 30 days of delivery [1].",
        sufficient: bool = True,
        contradictions: bool = False,
        raises: Exception | None = None,
    ) -> None:
        self.answer = answer
        self.sufficient = sufficient
        self.contradictions = contradictions
        self.raises = raises
        self.calls: list[dict[str, Any]] = []

    async def areason(self, question: str, **kwargs: Any) -> Any:
        from app.models.response_models import AnswerConfidence, FinishReason
        from app.reasoning.planner import heuristic_plan
        from app.reasoning.reasoning import ReasoningOutcome, ReasoningTrace

        self.calls.append({"question": question, **kwargs})
        if self.raises is not None:
            raise self.raises

        bundle = build_bundle(
            query=question, sufficient=self.sufficient, contradictions=self.contradictions
        )
        return ReasoningOutcome(
            answer=self.answer if self.sufficient else "I don't have enough supporting information.",
            bundle=bundle,
            plan=heuristic_plan(question),
            trace=ReasoningTrace(generator="stub"),
            confidence=(
                AnswerConfidence.HIGH if self.sufficient else AnswerConfidence.INSUFFICIENT_EVIDENCE
            ),
            finish_reason=FinishReason.STOP if self.sufficient else FinishReason.NO_EVIDENCE,
            grounded=self.sufficient,
            follow_up_questions=["Which department does this apply to?"],
        )

    def build_citations(self, outcome: Any) -> list[Any]:
        from app.models.response_models import EvidenceItem as PublicEvidence

        citations: list[PublicEvidence] = []
        for citation, item in zip(outcome.bundle.citations, outcome.bundle.items):
            citations.append(
                PublicEvidence.from_metadata(
                    chunk_id=item.chunk_id,
                    content=item.content,
                    metadata=item.metadata,
                    score=item.score,
                    rank=citation.index,
                )
            )
        return citations


@pytest.fixture()
def stub_engine() -> StubEngine:
    return StubEngine()


@pytest.fixture()
def chat_client(app_instance: Any, stub_engine: StubEngine) -> Any:
    """A test client with the reasoning engine dependency overridden."""
    from fastapi.testclient import TestClient

    from app.reasoning.reasoning import get_reasoning_engine

    app_instance.dependency_overrides[get_reasoning_engine] = lambda: stub_engine
    with TestClient(app_instance) as client:
        yield client
    app_instance.dependency_overrides.clear()


@pytest.fixture()
def chat_headers(chat_client: Any, settings: Any) -> dict[str, str]:
    from tests.conftest import TEST_PASSWORD, TEST_USERNAME

    response = chat_client.post(
        f"{settings.API_V1_PREFIX}/auth/login",
        data={"username": TEST_USERNAME, "password": TEST_PASSWORD},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def chat_url(settings: Any) -> str:
    return f"{settings.API_V1_PREFIX}/chat"


# --------------------------------------------------------------------- #
# Authorisation
# --------------------------------------------------------------------- #
class TestChatAuthorization:
    """The endpoint is JWT protected."""

    def test_anonymous_request_is_rejected(self, chat_client: Any, settings: Any) -> None:
        response = chat_client.post(chat_url(settings), json={"query": "returns policy?"})

        assert response.status_code == 401

    def test_invalid_token_is_rejected(self, chat_client: Any, settings: Any) -> None:
        response = chat_client.post(
            chat_url(settings),
            json={"query": "returns policy?"},
            headers={"Authorization": "Bearer not-a-real-token"},
        )

        assert response.status_code == 401

    def test_wrong_scheme_is_rejected(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        token = chat_headers["Authorization"].split(" ", 1)[1]
        response = chat_client.post(
            chat_url(settings),
            json={"query": "returns policy?"},
            headers={"Authorization": f"Basic {token}"},
        )

        assert response.status_code == 401

    def test_valid_token_is_accepted(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(
            chat_url(settings), json={"query": "returns policy?"}, headers=chat_headers
        )

        assert response.status_code == 200


# --------------------------------------------------------------------- #
# Response contract
# --------------------------------------------------------------------- #
class TestChatResponseContract:
    """Every required field is present and correctly typed."""

    @pytest.fixture()
    def payload(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> dict[str, Any]:
        response = chat_client.post(
            chat_url(settings),
            json={"query": "What is the returns window?"},
            headers=chat_headers,
        )
        assert response.status_code == 200, response.text
        return response.json()

    @pytest.mark.parametrize(
        "field",
        ["answer", "confidence", "citations", "sources_used", "processing_time"],
    )
    def test_required_fields_present(self, payload: dict[str, Any], field: str) -> None:
        assert field in payload

    def test_answer_is_non_empty(self, payload: dict[str, Any]) -> None:
        assert payload["answer"].strip()

    def test_confidence_is_a_known_band(self, payload: dict[str, Any]) -> None:
        from app.models.response_models import AnswerConfidence

        assert payload["confidence"] in {str(level) for level in AnswerConfidence}

    def test_confidence_score_is_normalised(self, payload: dict[str, Any]) -> None:
        assert 0.0 <= payload["confidence_score"] <= 1.0

    def test_citations_carry_provenance(self, payload: dict[str, Any]) -> None:
        assert payload["citations"]
        for citation in payload["citations"]:
            assert citation["chunk_id"]
            assert citation["document_id"]

    def test_citation_ranks_are_unique_and_sequential(self, payload: dict[str, Any]) -> None:
        ranks = [citation["rank"] for citation in payload["citations"]]

        assert ranks == list(range(1, len(ranks) + 1))

    def test_sources_used_are_deduplicated_by_document(
        self, payload: dict[str, Any]
    ) -> None:
        document_ids = [source["document_id"] for source in payload["sources_used"]]

        assert len(document_ids) == len(set(document_ids))

    def test_sources_reference_their_citation_indices(self, payload: dict[str, Any]) -> None:
        citation_indices = {citation["rank"] for citation in payload["citations"]}
        referenced = {
            index for source in payload["sources_used"] for index in source["citation_indices"]
        }

        assert referenced <= citation_indices

    def test_processing_time_is_positive(self, payload: dict[str, Any]) -> None:
        assert payload["processing_time"] > 0.0

    def test_processing_time_is_plausible(self, payload: dict[str, Any]) -> None:
        assert payload["processing_time"] < 30.0

    def test_session_id_is_allocated(self, payload: dict[str, Any]) -> None:
        assert payload["session_id"]

    def test_trace_is_hidden_outside_debug(self, payload: dict[str, Any]) -> None:
        assert payload.get("trace") is None

    def test_response_never_leaks_credentials(self, payload: dict[str, Any]) -> None:
        import json

        body = json.dumps(payload)

        assert "password123" not in body
        assert "$2b$" not in body


# --------------------------------------------------------------------- #
# Request handling
# --------------------------------------------------------------------- #
class TestChatRequestHandling:
    """Validation of the request surface and pass-through to the engine."""

    def test_missing_query_returns_422(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(chat_url(settings), json={}, headers=chat_headers)

        assert response.status_code == 422

    def test_blank_query_returns_422(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(
            chat_url(settings), json={"query": "  "}, headers=chat_headers
        )

        assert response.status_code == 422

    def test_overlong_query_returns_422(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(
            chat_url(settings), json={"query": "x" * 10_000}, headers=chat_headers
        )

        assert response.status_code == 422

    def test_out_of_range_top_k_returns_422(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(
            chat_url(settings),
            json={"query": "returns policy?", "top_k": 500},
            headers=chat_headers,
        )

        assert response.status_code == 422

    def test_unknown_field_is_rejected(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(
            chat_url(settings),
            json={"query": "returns policy?", "not_a_field": True},
            headers=chat_headers,
        )

        assert response.status_code == 422

    def test_top_k_reaches_the_engine(
        self,
        chat_client: Any,
        settings: Any,
        chat_headers: dict[str, str],
        stub_engine: StubEngine,
    ) -> None:
        chat_client.post(
            chat_url(settings),
            json={"query": "returns policy?", "top_k": 7},
            headers=chat_headers,
        )

        assert stub_engine.calls[-1]["top_k"] == 7

    def test_filters_reach_the_engine(
        self,
        chat_client: Any,
        settings: Any,
        chat_headers: dict[str, str],
        stub_engine: StubEngine,
    ) -> None:
        response = chat_client.post(
            chat_url(settings),
            json={
                "query": "pallet scanning rules",
                "filters": {"warehouse": ["WH-MUMBAI-01"], "department": ["logistics"]},
            },
            headers=chat_headers,
        )

        assert response.status_code == 200
        applied = stub_engine.calls[-1]["filters"]
        assert applied is not None
        assert applied.warehouse == ["wh-mumbai-01"]

    def test_invalid_filter_range_returns_422(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(
            chat_url(settings),
            json={
                "query": "recent policy changes",
                "filters": {"date_from": "2026-06-01", "date_to": "2026-01-01"},
            },
            headers=chat_headers,
        )

        assert response.status_code == 422

    def test_supplied_session_id_is_echoed(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(
            chat_url(settings),
            json={"query": "returns policy?", "session_id": "sess-abc123"},
            headers=chat_headers,
        )

        assert response.json()["session_id"] == "sess-abc123"

    def test_history_is_forwarded(
        self,
        chat_client: Any,
        settings: Any,
        chat_headers: dict[str, str],
        stub_engine: StubEngine,
    ) -> None:
        chat_client.post(
            chat_url(settings),
            json={
                "query": "and for perishables?",
                "history": [
                    {"role": "user", "content": "What is the returns window?"},
                    {"role": "assistant", "content": "Thirty days."},
                ],
            },
            headers=chat_headers,
        )

        assert len(stub_engine.calls[-1]["history"]) == 2

    def test_include_evidence_false_omits_citations(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(
            chat_url(settings),
            json={"query": "returns policy?", "include_evidence": False},
            headers=chat_headers,
        )

        assert response.json()["citations"] == []


# --------------------------------------------------------------------- #
# Uncertainty and conflict reporting
# --------------------------------------------------------------------- #
class TestUncertaintyHandling:
    """Thin evidence yields an explicit refusal rather than a fabricated answer."""

    @pytest.fixture()
    def uncertain_client(self, app_instance: Any) -> Any:
        from fastapi.testclient import TestClient

        from app.reasoning.reasoning import get_reasoning_engine

        app_instance.dependency_overrides[get_reasoning_engine] = lambda: StubEngine(
            sufficient=False
        )
        with TestClient(app_instance) as client:
            yield client
        app_instance.dependency_overrides.clear()

    @pytest.fixture()
    def uncertain_payload(
        self, uncertain_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> dict[str, Any]:
        response = uncertain_client.post(
            chat_url(settings),
            json={"query": "What is the airspeed velocity of a laden swallow?"},
            headers=chat_headers,
        )
        assert response.status_code == 200
        return response.json()

    def test_confidence_signals_insufficient_evidence(
        self, uncertain_payload: dict[str, Any]
    ) -> None:
        assert uncertain_payload["confidence"] == "insufficient_evidence"

    def test_no_citations_are_returned(self, uncertain_payload: dict[str, Any]) -> None:
        assert uncertain_payload["citations"] == []

    def test_no_sources_are_claimed(self, uncertain_payload: dict[str, Any]) -> None:
        assert uncertain_payload["sources_used"] == []

    def test_answer_is_not_grounded(self, uncertain_payload: dict[str, Any]) -> None:
        assert uncertain_payload["grounded"] is False

    def test_uncertainty_reason_is_explained(
        self, uncertain_payload: dict[str, Any]
    ) -> None:
        assert uncertain_payload.get("uncertainty_reason")

    def test_finish_reason_records_missing_evidence(
        self, uncertain_payload: dict[str, Any]
    ) -> None:
        assert uncertain_payload["finish_reason"] == "no_evidence"


class TestContradictionReporting:
    """Detected conflicts are surfaced to the caller."""

    @pytest.fixture()
    def conflicted_client(self, app_instance: Any) -> Any:
        from fastapi.testclient import TestClient

        from app.reasoning.reasoning import get_reasoning_engine

        app_instance.dependency_overrides[get_reasoning_engine] = lambda: StubEngine(
            contradictions=True
        )
        with TestClient(app_instance) as client:
            yield client
        app_instance.dependency_overrides.clear()

    def test_contradictions_are_reported(
        self, conflicted_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        payload = conflicted_client.post(
            chat_url(settings), json={"query": "returns window?"}, headers=chat_headers
        ).json()

        assert payload["contradictions"]
        assert payload["contradictions"][0]["citations"] == [1, 2]


# --------------------------------------------------------------------- #
# Error handling
# --------------------------------------------------------------------- #
class TestChatErrorHandling:
    """Backend failures degrade into clean HTTP errors, never stack traces."""

    def _client(self, app_instance: Any, engine: StubEngine) -> Any:
        from fastapi.testclient import TestClient

        from app.reasoning.reasoning import get_reasoning_engine

        app_instance.dependency_overrides[get_reasoning_engine] = lambda: engine
        return TestClient(app_instance, raise_server_exceptions=False)

    def test_retrieval_failure_returns_503(
        self, app_instance: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        from app.retrieval.retriever import RetrievalError

        client = self._client(app_instance, StubEngine(raises=RetrievalError("chroma down")))
        response = client.post(
            chat_url(settings), json={"query": "returns policy?"}, headers=chat_headers
        )

        assert response.status_code == 503

    def test_reasoning_error_returns_422(
        self, app_instance: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        from app.reasoning.reasoning import ReasoningError

        client = self._client(app_instance, StubEngine(raises=ReasoningError("bad question")))
        response = client.post(
            chat_url(settings), json={"query": "returns policy?"}, headers=chat_headers
        )

        assert response.status_code == 422

    def test_timeout_returns_504(
        self, app_instance: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        client = self._client(app_instance, StubEngine(raises=TimeoutError("too slow")))
        response = client.post(
            chat_url(settings), json={"query": "returns policy?"}, headers=chat_headers
        )

        assert response.status_code == 504

    def test_unexpected_error_returns_503_not_500(
        self, app_instance: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        client = self._client(app_instance, StubEngine(raises=RuntimeError("boom")))
        response = client.post(
            chat_url(settings), json={"query": "returns policy?"}, headers=chat_headers
        )

        assert response.status_code == 503

    def test_error_body_hides_internal_details(
        self, app_instance: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        client = self._client(app_instance, StubEngine(raises=RuntimeError("secret internals")))
        body = client.post(
            chat_url(settings), json={"query": "returns policy?"}, headers=chat_headers
        ).text

        assert "secret internals" not in body


# --------------------------------------------------------------------- #
# Companion routes
# --------------------------------------------------------------------- #
class TestChatCompanionRoutes:
    """Session allocation and capability discovery."""

    def test_session_route_requires_auth(self, chat_client: Any, settings: Any) -> None:
        assert chat_client.post(f"{chat_url(settings)}/session").status_code == 401

    def test_session_route_issues_an_identifier(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        response = chat_client.post(f"{chat_url(settings)}/session", headers=chat_headers)

        assert response.status_code == 201
        assert response.json()["session_id"].startswith("sess-")

    def test_sessions_are_unique(
        self, chat_client: Any, settings: Any, chat_headers: dict[str, str]
    ) -> None:
        first = chat_client.post(f"{chat_url(settings)}/session", headers=chat_headers).json()
        second = chat_client.post(f"{chat_url(settings)}/session", headers=chat_headers).json()

        assert first["session_id"] != second["session_id"]

    def test_capabilities_requires_auth(self, chat_client: Any, settings: Any) -> None:
        assert chat_client.get(f"{chat_url(settings)}/capabilities").status_code == 401


# --------------------------------------------------------------------- #
# Evidence layer used by the endpoint
# --------------------------------------------------------------------- #
class TestEvidenceLayer:
    """Merging, deduplication, contradiction detection and confidence scoring."""

    def _hits(self) -> list[Any]:
        from tests.test_retriever import make_hit

        return [
            make_hit(
                chunk_id="a::0",
                content="Returns are accepted within 30 days of delivery.",
                score=0.9,
            ),
            make_hit(
                chunk_id="b::0",
                content="Returns are accepted within 30 days of delivery.",
                score=0.7,
            ),
            make_hit(
                chunk_id="c::0",
                content="Warehouse pallets are scanned within 4 hours of arrival.",
                score=0.6,
            ),
        ]

    def test_merge_keeps_the_best_score_per_chunk(self) -> None:
        from app.reasoning.evidence import merge_hits

        hits = self._hits()
        merged = merge_hits([("q1", hits[:1]), ("q2", hits[:1])])

        assert len(merged) == 1
        assert merged[0].support_count == 2

    def test_deduplicate_removes_identical_passages(self) -> None:
        from app.reasoning.evidence import deduplicate, merge_hits

        survivors, removed = deduplicate(merge_hits([("q", self._hits())]))

        assert removed == 1
        assert len(survivors) == 2

    def test_empty_evidence_is_insufficient(self) -> None:
        from app.reasoning.evidence import ConfidenceLevel, compute_confidence

        score, level, reason = compute_confidence([], [])

        assert score == 0.0
        assert level is ConfidenceLevel.INSUFFICIENT
        assert reason

    def test_strong_evidence_scores_above_the_floor(self) -> None:
        from app.reasoning.evidence import MIN_CONFIDENCE_SCORE, assemble_evidence

        bundle = assemble_evidence("returns window", [("returns window", self._hits())])

        assert bundle.confidence_score >= MIN_CONFIDENCE_SCORE
        assert bundle.sufficient is True

    def test_contradictions_lower_confidence(self) -> None:
        from app.reasoning.evidence import (
            Contradiction,
            ContradictionType,
            assemble_evidence,
            compute_confidence,
        )

        bundle = assemble_evidence("returns window", [("returns window", self._hits())])
        clean, _, _ = compute_confidence(bundle.items, [])
        conflict = Contradiction(
            type=ContradictionType.NUMERIC,
            left_chunk_id=bundle.items[0].chunk_id,
            right_chunk_id=bundle.items[-1].chunk_id,
            left_citation=1,
            right_citation=len(bundle.items),
            description="Conflicting day values: [30.0] vs [14.0].",
            severity=0.9,
        )
        penalised, _, _ = compute_confidence(bundle.items, [conflict])

        assert penalised < clean

    def test_numeric_conflict_is_detected(self) -> None:
        from app.reasoning.evidence import EvidenceItem, detect_contradictions

        items = [
            EvidenceItem(
                chunk_id="p1::0",
                document_id="p1",
                content="Customers may return items within 30 days of delivery for a refund.",
                score=0.9,
            ),
            EvidenceItem(
                chunk_id="p2::0",
                document_id="p2",
                content="Customers may return items within 14 days of delivery for a refund.",
                score=0.85,
            ),
        ]

        assert detect_contradictions(items)

    def test_unrelated_passages_are_not_flagged(self) -> None:
        from app.reasoning.evidence import EvidenceItem, detect_contradictions

        items = [
            EvidenceItem(
                chunk_id="p1::0",
                document_id="p1",
                content="Customers may return items within 30 days of delivery.",
                score=0.9,
            ),
            EvidenceItem(
                chunk_id="p2::0",
                document_id="p2",
                content="Pallets arrive at the loading bay every 4 hours during peak season.",
                score=0.85,
            ),
        ]

        assert detect_contradictions(items) == []

    def test_citations_are_one_based_and_ordered(self) -> None:
        from app.reasoning.evidence import assemble_evidence

        bundle = assemble_evidence("returns window", [("returns window", self._hits())])

        assert [citation.index for citation in bundle.citations] == list(
            range(1, len(bundle.items) + 1)
        )

    def test_context_block_respects_budget(self) -> None:
        from app.reasoning.evidence import assemble_evidence

        bundle = assemble_evidence("returns window", [("returns window", self._hits())])

        assert len(bundle.context_block(max_chars=120)) <= 400

    def test_jaccard_similarity_is_bounded(self) -> None:
        from app.reasoning.evidence import jaccard_similarity

        assert jaccard_similarity("a b c", "a b d") == pytest.approx(0.5)
        assert jaccard_similarity("", "") == 0.0