
from datetime import date

import pytest

from schemas.chunk_schemas import FilingChunk
from vector_store.chroma_store import (
    ChromaStore,
    ChromaStoreError,
)


@pytest.fixture
def store(tmp_path):
    return ChromaStore(
        persist_directory=str(tmp_path / "test_db"),
        collection_name="test_filings",
        embedding_dimension=3,
    )


@pytest.fixture
def sample_chunk():
    return FilingChunk(
        chunk_id="chunk_001",
        ticker="AAPL",
        cik="0000320193",
        form="10-K",
        filing_date=date(2026, 11, 3),
        report_date=date(2026, 9, 26),
        accession_number="0000320193-26-000026",
        source_url="https://www.sec.gov/example",
        item_number="7",
        section_title="Management Discussion",
        chunk_index=0,
        content="Apple reported strong revenue growth.",
        character_count=38,
    )


def test_store_initializes(store):
    assert store.count() == 0


def test_add_chunks(store, sample_chunk):
    embeddings = [[0.6, 0.8, 0.0]]

    inserted = store.add_chunks(
        [sample_chunk],
        embeddings,
    )

    assert inserted == 1
    assert store.count() == 1


def test_upsert_does_not_duplicate_chunks(
    store,
    sample_chunk,
):
    embeddings = [[0.6, 0.8, 0.0]]

    store.add_chunks([sample_chunk], embeddings)
    store.add_chunks([sample_chunk], embeddings)

    assert store.count() == 1


def test_search_returns_relevant_chunk(
    store,
    sample_chunk,
):
    store.add_chunks(
        [sample_chunk],
        [[0.6, 0.8, 0.0]],
    )

    results = store.search(
        query_embedding=[0.6, 0.8, 0.0],
        n_results=5,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk_001"
    assert "revenue growth" in results[0]["content"]
    assert results[0]["metadata"]["ticker"] == "AAPL"


def test_search_supports_ticker_filter(
    store,
    sample_chunk,
):
    store.add_chunks(
        [sample_chunk],
        [[0.6, 0.8, 0.0]],
    )

    results = store.search(
        query_embedding=[0.6, 0.8, 0.0],
        ticker="MSFT",
    )

    assert results == []


def test_search_supports_multiple_filters(
    store,
    sample_chunk,
):
    store.add_chunks(
        [sample_chunk],
        [[0.6, 0.8, 0.0]],
    )

    results = store.search(
        query_embedding=[0.6, 0.8, 0.0],
        ticker="AAPL",
        form="10-K",
        item_number="7",
    )

    assert len(results) == 1


def test_empty_chunk_list_returns_zero(store):
    assert store.add_chunks([], []) == 0


def test_mismatched_embedding_count_is_rejected(
    store,
    sample_chunk,
):
    with pytest.raises(ChromaStoreError):
        store.add_chunks(
            [sample_chunk],
            [],
        )


def test_invalid_embedding_dimension_is_rejected(
    store,
    sample_chunk,
):
    with pytest.raises(ChromaStoreError):
        store.add_chunks(
            [sample_chunk],
            [[0.6, 0.8]],
        )


def test_duplicate_ids_in_same_batch_are_rejected(
    store,
    sample_chunk,
):
    with pytest.raises(ChromaStoreError):
        store.add_chunks(
            [sample_chunk, sample_chunk],
            [
                [0.6, 0.8, 0.0],
                [0.6, 0.8, 0.0],
            ],
        )
