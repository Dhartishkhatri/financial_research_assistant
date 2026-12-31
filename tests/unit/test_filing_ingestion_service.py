
from datetime import date, datetime, timezone
from unittest.mock import Mock

import pytest

from schemas.filing_schemas import SECFiling
from schemas.chunk_schemas import FilingChunk

from ingestion.filing_ingestion_service import (
    FilingIngestionService,
    FilingIngestionError,
)
from tests.unit.test_embedding_service import embedding_service


@pytest.fixture
def filing():
    return SECFiling(
        ticker="AAPL",
        cik="0000320193",
        form="10-K",
        filing_date=date(2026, 11, 3),
        report_date=date(2026, 9, 26),
        accession_number="0000320193-26-000026",
        primary_document="aapl-20260926.htm",
        filing_url="https://www.sec.gov/example",
        local_path="data/filings/AAPL/example/aapl.htm",
    )


@pytest.fixture
def sample_chunks():
    return [
        FilingChunk(
            chunk_id=f"chunk_{i}",
            ticker="AAPL",
            cik="0000320193",
            form="10-K",
            filing_date=date(2026, 11, 3),
            report_date=date(2026, 9, 26),
            accession_number="0000320193-26-000026",
            source_url="https://www.sec.gov/example",
            item_number="7",
            section_title="Management Discussion",
            chunk_index=i,
            content=f"Apple financial discussion, chunk {i}.",
            character_count=40,
        )
        for i in range(3)
    ]


@pytest.fixture
def dependencies(sample_chunks):
    parser = Mock()
    parser.parse_filing.return_value = Mock()

    chunker = Mock()
    chunker.chunk_filing.return_value = sample_chunks

    embedding_service = Mock()

    embedding_service.encode_documents.side_effect = (
    lambda texts: [
        [0.6, 0.8, 0.0]
        for _ in texts
        ]
    )

    vector_store = Mock()
    vector_store.add_chunks.side_effect = lambda chunks, embeddings: len(chunks)

    return parser, chunker, embedding_service, vector_store


def build_service(dependencies, batch_size=32):
    parser, chunker, embedding_service, vector_store = dependencies

    return FilingIngestionService(
        parser=parser,
        chunker=chunker,
        embedding_service=embedding_service,
        vector_store=vector_store,
        batch_size=batch_size,
        clock=lambda: datetime(
            2026, 12, 30, tzinfo=timezone.utc
        ),
    )


def test_successful_filing_ingestion(filing, dependencies):
    service = build_service(dependencies)

    result = service.ingest_filing(filing)

    assert result.status == "COMPLETED"
    assert result.total_chunks == 3
    assert result.embeddings_generated == 3
    assert result.chunks_stored == 3
    assert result.batches_processed == 1

    parser, chunker, embedding_service, vector_store = dependencies

    parser.parse_filing.assert_called_once_with(filing)
    chunker.chunk_filing.assert_called_once()
    embedding_service.encode_documents.assert_called_once()
    vector_store.add_chunks.assert_called_once()


def test_ingestion_processes_multiple_batches(
    filing,
    dependencies,
):
    service = build_service(
        dependencies,
        batch_size=2,
    )

    result = service.ingest_filing(filing)

    assert result.total_chunks == 3
    assert result.chunks_stored == 3
    assert result.batches_processed == 2

    _, _, embedding_service, vector_store = dependencies

    assert embedding_service.encode_documents.call_count == 2
    assert vector_store.add_chunks.call_count == 2


def test_empty_filing_returns_empty_summary(
    filing,
    dependencies,
):
    parser, chunker, embedding_service, vector_store = dependencies
    chunker.chunk_filing.return_value = []

    service = build_service(dependencies)

    result = service.ingest_filing(filing)

    assert result.status == "EMPTY"
    assert result.total_chunks == 0
    assert result.chunks_stored == 0
    assert result.batches_processed == 0

    embedding_service.encode_documents.assert_not_called()
    vector_store.add_chunks.assert_not_called()


def test_embedding_failure_raises_ingestion_error(
    filing,
    dependencies,
):
    _, _, embedding_service, _ = dependencies
    embedding_service.encode_documents.side_effect = RuntimeError(
        "Model unavailable"
    )

    service = build_service(dependencies)

    with pytest.raises(FilingIngestionError):
        service.ingest_filing(filing)


def test_storage_failure_raises_ingestion_error(
    filing,
    dependencies,
):
    _, _, _, vector_store = dependencies
    vector_store.add_chunks.side_effect = RuntimeError(
        "Database unavailable"
    )

    service = build_service(dependencies)

    with pytest.raises(FilingIngestionError):
        service.ingest_filing(filing)


def test_embedding_count_mismatch_raises_error(
    filing,
    dependencies,
):
    _, _, embedding_service, _ = dependencies

    # Disable the fixture's dynamic side_effect.
    embedding_service.encode_documents.side_effect = None

    # Return zero embeddings to simulate a mismatch.
    embedding_service.encode_documents.return_value = []

    service = build_service(dependencies)

    with pytest.raises(
        FilingIngestionError,
        match="Embedding count does not match chunk count",
    ):
        service.ingest_filing(filing)