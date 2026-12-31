from datetime import date

import pytest

from schemas.retrieval_schemas import RetrievedChunk
from services.context_builder import (
    ContextBuilder,
    ContextBuilderError,
)


@pytest.fixture
def sample_chunks():
    return [
        RetrievedChunk(
            chunk_id="chunk-001",
            content="Apple faces risks from global supply-chain disruptions.",
            ticker="AAPL",
            cik="0000320193",
            form="10-K",
            filing_date=date(2026, 11, 3),
            report_date=date(2026, 9, 26),
            accession_number="0000320193-26-000026",
            source_url="https://www.sec.gov/example-1",
            item_number="1A",
            section_title="Risk Factors",
            chunk_index=0,
            similarity=0.82,
            distance=0.18,
        ),
        RetrievedChunk(
            chunk_id="chunk-002",
            content="Changes in regulations may affect Apple's business.",
            ticker="AAPL",
            cik="0000320193",
            form="10-K",
            filing_date=date(2026, 11, 3),
            report_date=date(2026, 9, 26),
            accession_number="0000320193-26-000026",
            source_url="https://www.sec.gov/example-2",
            item_number="1A",
            section_title="Risk Factors",
            chunk_index=1,
            similarity=0.78,
            distance=0.22,
        ),
    ]


def test_build_creates_evidence_references(sample_chunks):
    builder = ContextBuilder()

    result = builder.build(
        question="What are Apple's major risks?",
        chunks=sample_chunks,
    )

    assert result.question == "What are Apple's major risks?"
    assert result.total_evidence == 2
    assert len(result.evidence) == 2

    assert result.evidence[0].evidence_id == "E1"
    assert result.evidence[0].chunk_id == "chunk-001"

    assert result.evidence[1].evidence_id == "E2"
    assert result.evidence[1].chunk_id == "chunk-002"


def test_build_preserves_source_metadata(sample_chunks):
    builder = ContextBuilder()

    result = builder.build(
        question="What are Apple's major risks?",
        chunks=sample_chunks,
    )

    evidence = result.evidence[0]

    assert evidence.ticker == "AAPL"
    assert evidence.form == "10-K"
    assert evidence.filing_date == date(2026, 11, 3)
    assert evidence.accession_number == "0000320193-26-000026"
    assert evidence.item_number == "1A"
    assert evidence.section_title == "Risk Factors"
    assert evidence.source_url == "https://www.sec.gov/example-1"
    assert evidence.similarity == 0.82


def test_build_includes_content_in_context(sample_chunks):
    builder = ContextBuilder()

    result = builder.build(
        question="What are Apple's major risks?",
        chunks=sample_chunks,
    )

    assert "[E1]" in result.context_text
    assert "[E2]" in result.context_text
    assert "global supply-chain disruptions" in result.context_text
    assert "Changes in regulations" in result.context_text


def test_build_returns_empty_context_when_no_chunks():
    builder = ContextBuilder()

    result = builder.build(
        question="What are Apple's major risks?",
        chunks=[],
    )

    assert result.context_text == ""
    assert result.evidence == []
    assert result.total_evidence == 0


def test_build_respects_max_context_chars(sample_chunks):
    # First determine the complete context size.
    unrestricted_builder = ContextBuilder(
        max_context_chars=100_000
    )

    complete_result = unrestricted_builder.build(
        question="What are Apple's major risks?",
        chunks=sample_chunks,
    )

    complete_length = len(complete_result.context_text)

    # Set a limit smaller than the complete context.
    restricted_builder = ContextBuilder(
        max_context_chars=complete_length - 1
    )

    result = restricted_builder.build(
        question="What are Apple's major risks?",
        chunks=sample_chunks,
    )

    assert len(result.context_text) <= complete_length - 1
    assert result.total_evidence < len(sample_chunks)


@pytest.mark.parametrize(
    "invalid_limit",
    [0, -1, True, 1.5, "1000", None],
)
def test_invalid_max_context_chars_raises_error(invalid_limit):
    with pytest.raises(ValueError):
        ContextBuilder(max_context_chars=invalid_limit)


@pytest.mark.parametrize(
    "invalid_question",
    ["", "   ", None, 123],
)
def test_invalid_question_raises_error(sample_chunks, invalid_question):
    builder = ContextBuilder()

    with pytest.raises(ValueError):
        builder.build(
            question=invalid_question,
            chunks=sample_chunks,
        )


@pytest.mark.parametrize(
    "invalid_chunks",
    [None, "not a list", {}, 123],
)
def test_invalid_chunks_raises_error(invalid_chunks):
    builder = ContextBuilder()

    with pytest.raises(ValueError):
        builder.build(
            question="What are Apple's major risks?",
            chunks=invalid_chunks,
        )