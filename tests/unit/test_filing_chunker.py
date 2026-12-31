from datetime import date

import pytest
from ingestion.sec_filing_parser import SECFilingParser
from ingestion.filing_chunker import FilingChunker
from schemas.parsed_filing_schemas import (
    FilingSection,
    ParsedFiling,
)


@pytest.fixture
def sample_filing():
    sections = [
        FilingSection(
            item_number="1A",
            title="Risk Factors",
            content=(
                "Paragraph one. " * 30
                + "\n\n"
                + "Paragraph two. " * 30
                + "\n\n"
                + "Paragraph three. " * 30
            ),
            sequence=0,
        ),
        FilingSection(
            item_number="7",
            title="Management Discussion",
            content="Revenue increased during the year.",
            sequence=1,
        ),
    ]

    return ParsedFiling(
        ticker="AAPL",
        cik="0000320193",
        form="10-K",
        filing_date=date(2026, 11, 3),
        report_date=date(2026, 9, 26),
        accession_number="0000320193-26-000026",
        source_url="https://www.sec.gov/example",
        sections=sections,
    )


def test_chunker_returns_chunks(sample_filing):
    chunker = FilingChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_filing(sample_filing)

    assert len(chunks) > 1


def test_chunks_preserve_filing_metadata(sample_filing):
    chunker = FilingChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_filing(sample_filing)

    for chunk in chunks:
        assert chunk.ticker == "AAPL"
        assert chunk.form == "10-K"
        assert chunk.accession_number == (
            "0000320193-26-000026"
        )


def test_chunks_preserve_section_metadata(sample_filing):
    chunker = FilingChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_filing(sample_filing)

    assert {chunk.item_number for chunk in chunks} == {"1A", "7"}


def test_chunk_size_is_respected(sample_filing):
    chunker = FilingChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_filing(sample_filing)

    assert all(
        chunk.character_count <= 500
        for chunk in chunks
    )


def test_chunk_ids_are_unique(sample_filing):
    chunker = FilingChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_filing(sample_filing)

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_chunk_ids_are_deterministic(sample_filing):
    chunker = FilingChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    first = chunker.chunk_filing(sample_filing)
    second = chunker.chunk_filing(sample_filing)

    assert [c.chunk_id for c in first] == [
        c.chunk_id for c in second
    ]


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        FilingChunker(
            chunk_size=1000,
            chunk_overlap=1000,
        )


def test_large_single_paragraph_is_split():
    chunker = FilingChunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=20,
    )

    text = "financial data " * 100

    chunks = chunker._create_text_chunks(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)

def test_no_chunk_exceeds_configured_size(sample_filing):
    chunker = FilingChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_filing(sample_filing)

    assert all(
        len(chunk.content) <= 500
        for chunk in chunks
    )


def test_overlap_does_not_break_chunk_size_limit():
    chunker = FilingChunker(
        chunk_size=100,
        chunk_overlap=40,
        min_chunk_size=20,
    )

    content = "\n\n".join(
        [f"Paragraph number {i}. " * 5 for i in range(20)]
    )

    chunks = chunker._create_text_chunks(content)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_no_chunk_exceeds_configured_size(sample_filing):
    chunker = FilingChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_filing(sample_filing)

    assert all(
        len(chunk.content) <= 500
        for chunk in chunks
    )


def test_overlap_does_not_break_chunk_size_limit():
    chunker = FilingChunker(
        chunk_size=100,
        chunk_overlap=40,
        min_chunk_size=20,
    )

    content = "\n\n".join(
        [f"Paragraph number {i}. " * 5 for i in range(20)]
    )

    chunks = chunker._create_text_chunks(content)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)