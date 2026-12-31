
import numpy as np
import pytest

from embeddings.embedding_service import (
    EmbeddingService,
    EmbeddingServiceError,
)


class FakeEmbeddingModel:

    def get_embedding_dimension(self):
        return 3

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        return np.array(
            [
                [0.6, 0.8, 0.0]
                for _ in texts
            ],
            dtype=np.float32,
        )


@pytest.fixture
def embedding_service():
    return EmbeddingService(
        model=FakeEmbeddingModel()
    )


def test_embedding_dimension(embedding_service):
    assert embedding_service.embedding_dimension == 3


def test_encode_documents_returns_vectors(embedding_service):
    result = embedding_service.encode_documents(
        [
            "Apple revenue increased.",
            "Apple operating margin improved.",
        ]
    )

    assert len(result) == 2
    assert len(result[0]) == 3


def test_encode_query_returns_single_vector(embedding_service):
    result = embedding_service.encode_query(
        "Why did Apple's revenue increase?"
    )

    assert len(result) == 3


def test_document_embeddings_are_normalized(embedding_service):
    result = embedding_service.encode_documents(
        ["Apple revenue increased."]
    )

    vector = np.array(result[0])

    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_empty_document_is_rejected(embedding_service):
    with pytest.raises(EmbeddingServiceError):
        embedding_service.encode_documents([""])


def test_empty_query_is_rejected(embedding_service):
    with pytest.raises(EmbeddingServiceError):
        embedding_service.encode_query("   ")


def test_single_string_is_rejected_for_documents(embedding_service):
    with pytest.raises(EmbeddingServiceError):
        embedding_service.encode_documents(
            "Apple revenue increased."
        )
