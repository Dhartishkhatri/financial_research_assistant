from datetime import date

import pytest
from pydantic import ValidationError

from schemas.rag_schemas import (
    EvidenceReference,
    RAGAnswer,
)


@pytest.fixture
def sample_evidence():
    return EvidenceReference(
        evidence_id="E1",
        chunk_id="chunk-001",
        ticker="AAPL",
        form="10-K",
        filing_date=date(2026, 11, 3),
        accession_number="0000320193-26-000026",
        item_number="1A",
        section_title="Risk Factors",
        source_url="https://www.sec.gov/example",
        similarity=0.82,
    )


def test_create_rag_answer(sample_evidence):
    result = RAGAnswer(
        question="What are Apple's major risks?",
        answer="Apple faces supply-chain risks. [E1]",
        evidence=[sample_evidence],
        cited_evidence_ids=["E1"],
        invalid_citation_ids=[],
        citation_validation_passed=True,
        insufficient_evidence=False,
    )

    assert result.question == "What are Apple's major risks?"
    assert result.cited_evidence_ids == ["E1"]
    assert result.citation_validation_passed is True
    assert len(result.evidence) == 1


def test_rag_answer_supports_invalid_citations(sample_evidence):
    result = RAGAnswer(
        question="What are Apple's major risks?",
        answer="Apple faces risks. [E3]",
        evidence=[sample_evidence],
        cited_evidence_ids=["E3"],
        invalid_citation_ids=["E3"],
        citation_validation_passed=False,
        insufficient_evidence=False,
    )

    assert result.invalid_citation_ids == ["E3"]
    assert result.citation_validation_passed is False


def test_rag_answer_supports_insufficient_evidence():
    result = RAGAnswer(
        question="What are Apple's major risks?",
        answer="Insufficient evidence in the retrieved SEC filing passages.",
        evidence=[],
        cited_evidence_ids=[],
        invalid_citation_ids=[],
        citation_validation_passed=True,
        insufficient_evidence=True,
    )

    assert result.insufficient_evidence is True
    assert result.evidence == []


def test_rag_answer_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        RAGAnswer(
            question="Test",
            answer="Test answer",
            evidence=[],
            cited_evidence_ids=[],
            invalid_citation_ids=[],
            citation_validation_passed=True,
            insufficient_evidence=False,
            unexpected_field="not allowed",
        )