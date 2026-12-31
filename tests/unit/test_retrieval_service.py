
from datetime import date
from unittest.mock import Mock

import pytest

from services.retrieval_service import (
    RetrievalService,
    RetrievalServiceError,
)


@pytest.fixture
def embedding_service():
    service = Mock()
    service.encode_query.return_value = [0.1] * 384
    return service


@pytest.fixture
def vector_store():
    store = Mock()
    store.search.return_value = [
        {
            "chunk_id": "chunk-001",
            "content": "Apple identifies geopolitical risks.",
            "metadata": {
                "ticker": "AAPL",
                "cik": "0000320193",
                "form": "10-K",
                "filing_date": "2026-11-03",
                "report_date": "2026-09-26",
                "accession_number": "0000320193-26-000026",
                "source_url": "https://www.sec.gov/example",
                "item_number": "1A",
                "section_title": "Risk Factors",
                "chunk_index": 0,
            },
            "similarity": 0.85,
            "distance": 0.15,
        }
    ]
    return store


@pytest.fixture
def retrieval_service(embedding_service, vector_store):
    return RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


def test_retrieve_returns_structured_chunks(
    retrieval_service,
    embedding_service,
    vector_store,
):
    results = retrieval_service.retrieve(
        query="What are Apple's risks?",
        ticker="aapl",
        top_k=5,
        form="10-K",
        item_number="1A",
    )

    assert len(results) == 1
    assert results[0].ticker == "AAPL"
    assert results[0].item_number == "1A"
    assert results[0].similarity == 0.85
    assert results[0].filing_date == date(2026, 11, 3)

    embedding_service.encode_query.assert_called_once()
    vector_store.search.assert_called_once()

    search_kwargs = vector_store.search.call_args.kwargs

    assert search_kwargs["ticker"] == "AAPL"
    assert search_kwargs["form"] == "10-K"
    assert search_kwargs["item_number"] == "1A"
    assert search_kwargs["n_results"] == 5


def test_retrieve_rejects_empty_query(retrieval_service):
    with pytest.raises(ValueError):
        retrieval_service.retrieve(
            query=" ",
            ticker="AAPL",
        )


def test_retrieve_rejects_empty_ticker(retrieval_service):
    with pytest.raises(ValueError):
        retrieval_service.retrieve(
            query="Apple risks",
            ticker=" ",
        )


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_retrieve_rejects_invalid_top_k(
    retrieval_service,
    top_k,
):
    with pytest.raises(ValueError):
        retrieval_service.retrieve(
            query="Apple risks",
            ticker="AAPL",
            top_k=top_k,
        )


def test_retrieve_rejects_unsupported_form(retrieval_service):
    with pytest.raises(ValueError):
        retrieval_service.retrieve(
            query="Apple risks",
            ticker="AAPL",
            form="8-K",
        )


def test_retrieve_handles_empty_results(
    retrieval_service,
    vector_store,
):
    vector_store.search.return_value = []

    results = retrieval_service.retrieve(
        query="Apple risks",
        ticker="AAPL",
    )

    assert results == []


def test_retrieve_wraps_embedding_failure(
    retrieval_service,
    embedding_service,
):
    embedding_service.encode_query.side_effect = RuntimeError(
        "Embedding model unavailable"
    )

    with pytest.raises(RuntimeError):
        retrieval_service.retrieve(
            query="Apple risks",
            ticker="AAPL",
        )
