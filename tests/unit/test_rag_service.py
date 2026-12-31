from datetime import date
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

from schemas.retrieval_schemas import RetrievedChunk
from services.context_builder import ContextBuilder
from services.rag_service import (
    RAGService,
    RAGServiceError,
)


@pytest.fixture
def sample_chunks():
    return [
        RetrievedChunk(
            chunk_id="chunk-001",
            content="Apple faces supply-chain disruptions.",
            ticker="AAPL",
            cik="0000320193",
            form="10-K",
            filing_date=date(2026, 11, 3),
            report_date=date(2026, 9, 26),
            accession_number="0000320193-26-000026",
            source_url="https://www.sec.gov/example",
            item_number="1A",
            section_title="Risk Factors",
            chunk_index=0,
            similarity=0.82,
            distance=0.18,
        )
    ]


@pytest.fixture
def rag_dependencies(sample_chunks):
    retrieval_service = MagicMock()
    retrieval_service.retrieve.return_value = sample_chunks

    context_builder = ContextBuilder()

    llm = MagicMock()
    llm.invoke.return_value = AIMessage(
        content="Apple faces supply-chain risks. [E1]"
    )

    service = RAGService(
        retrieval_service=retrieval_service,
        context_builder=context_builder,
        llm=llm,
    )

    return service, retrieval_service, llm


def test_successful_answer_generation(rag_dependencies):
    service, retrieval_service, llm = rag_dependencies

    result = service.answer_question(
        question="What are Apple's major risks?",
        ticker="AAPL",
    )

    assert "supply-chain risks" in result.answer
    assert result.cited_evidence_ids == ["E1"]
    assert result.invalid_citation_ids == []
    assert result.citation_validation_passed is True
    assert result.insufficient_evidence is False

    retrieval_service.retrieve.assert_called_once()
    llm.invoke.assert_called_once()


def test_invalid_citation_is_detected(rag_dependencies):
    service, _, llm = rag_dependencies

    llm.invoke.return_value = AIMessage(
        content="Apple faces risks. [E1] [E3]"
    )

    result = service.answer_question(
        question="What are Apple's major risks?",
        ticker="AAPL",
    )

    assert result.cited_evidence_ids == ["E1", "E3"]
    assert result.invalid_citation_ids == ["E3"]
    assert result.citation_validation_passed is False


def test_citations_are_deduplicated(rag_dependencies):
    service, _, llm = rag_dependencies

    llm.invoke.return_value = AIMessage(
        content="Supply-chain risks [E1]. These risks are significant [E1]."
    )

    result = service.answer_question(
        question="What are Apple's major risks?",
        ticker="AAPL",
    )

    assert result.cited_evidence_ids == ["E1"]


def test_empty_retrieval_skips_llm(rag_dependencies):
    service, retrieval_service, llm = rag_dependencies

    retrieval_service.retrieve.return_value = []

    result = service.answer_question(
        question="What are Apple's major risks?",
        ticker="AAPL",
    )

    assert result.insufficient_evidence is True
    assert result.evidence == []
    assert result.cited_evidence_ids == []

    llm.invoke.assert_not_called()


def test_llm_exception_is_wrapped(rag_dependencies):
    service, _, llm = rag_dependencies

    llm.invoke.side_effect = RuntimeError("Ollama unavailable")

    with pytest.raises(RAGServiceError):
        service.answer_question(
            question="What are Apple's major risks?",
            ticker="AAPL",
        )


@pytest.mark.parametrize(
    "response",
    [
        AIMessage(content=""),
        AIMessage(content="   "),
    ],
)
def test_empty_llm_response_raises_error(rag_dependencies, response):
    service, _, llm = rag_dependencies

    llm.invoke.return_value = response

    with pytest.raises(RAGServiceError):
        service.answer_question(
            question="What are Apple's major risks?",
            ticker="AAPL",
        )


@pytest.mark.parametrize(
    "question,ticker",
    [
        ("", "AAPL"),
        ("   ", "AAPL"),
        ("What are Apple's risks?", ""),
        ("What are Apple's risks?", "   "),
    ],
)
def test_invalid_inputs_raise_error(
    rag_dependencies,
    question,
    ticker,
):
    service, _, _ = rag_dependencies

    with pytest.raises(ValueError):
        service.answer_question(
            question=question,
            ticker=ticker,
        )


def test_evidence_metadata_is_preserved(rag_dependencies):
    service, _, _ = rag_dependencies

    result = service.answer_question(
        question="What are Apple's major risks?",
        ticker="AAPL",
    )

    assert len(result.evidence) == 1
    assert result.evidence[0].chunk_id == "chunk-001"
    assert result.evidence[0].ticker == "AAPL"
    assert result.evidence[0].form == "10-K"
    assert result.evidence[0].source_url == "https://www.sec.gov/example"


@pytest.mark.parametrize(
    "answer",
    [
        "Apple faces supply-chain risks. [E1]",
        "Apple faces supply-chain risks. *E1*",
        "Apple faces supply-chain risks. `E1`",
    ],
)
def test_extracts_supported_citation_formats(
    rag_dependencies,
    answer,
):
    service, _, _ = rag_dependencies

    citations = service._extract_citations(answer)

    assert citations == ["E1"]


def test_citation_validation_fails_when_no_citations(
    rag_dependencies,
):
    service, _, llm = rag_dependencies

    llm.invoke.return_value = AIMessage(
        content="Apple faces several significant business risks."
    )

    result = service.answer_question(
        question="What are Apple's major risks?",
        ticker="AAPL",
    )

    assert result.cited_evidence_ids == []
    assert result.invalid_citation_ids == []
    assert result.citation_validation_passed is False


def test_invalid_markdown_citation_is_detected(
    rag_dependencies,
):
    service, _, llm = rag_dependencies

    llm.invoke.return_value = AIMessage(
        content="Apple faces regulatory risks. *E3*"
    )

    result = service.answer_question(
        question="What are Apple's major risks?",
        ticker="AAPL",
    )

    assert result.cited_evidence_ids == ["E3"]
    assert result.invalid_citation_ids == ["E3"]
    assert result.citation_validation_passed is False