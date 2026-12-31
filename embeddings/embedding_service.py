
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingServiceError(Exception):
    """Raised when embedding generation fails."""


class EmbeddingService:
    """
    Generates normalized text embeddings using Sentence Transformers.

    Responsibilities:
    1. Load the embedding model once.
    2. Generate embeddings for document chunks.
    3. Generate embeddings for user queries.
    4. Validate embedding dimensions and numerical values.
    """

    DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

    # BGE recommends this instruction for retrieval queries.
    QUERY_INSTRUCTION = (
        "Represent this sentence for searching relevant passages: "
    )

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        model=None,
    ):
        self.model_name = model_name

        try:
            # Dependency injection makes unit testing easier.
            self.model = model if model is not None else SentenceTransformer(
                model_name,
                device=device,
            )

            self.embedding_dimension = (
                self.model.get_embedding_dimension()
            )

            if not self.embedding_dimension:
                raise ValueError(
                    "Unable to determine embedding dimension."
                )

        except Exception as exc:
            raise EmbeddingServiceError(
                f"Unable to initialize embedding model: {model_name}"
            ) from exc

    def _validate_texts(
        self,
        texts: Sequence[str],
    ) -> list[str]:
        if isinstance(texts, str):
            raise EmbeddingServiceError(
                "Expected a sequence of texts, not a single string."
            )

        if not texts:
            raise EmbeddingServiceError(
                "At least one text is required."
            )

        validated = []

        for text in texts:
            if not isinstance(text, str):
                raise EmbeddingServiceError(
                    "Every input must be a string."
                )

            if not text.strip():
                raise EmbeddingServiceError(
                    "Empty or whitespace-only text is not allowed."
                )

            validated.append(text.strip())

        return validated

    def _encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        try:
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            embeddings = np.asarray(
                embeddings,
                dtype=np.float32,
            )

            expected_shape = (
                len(texts),
                self.embedding_dimension,
            )

            if embeddings.shape != expected_shape:
                raise EmbeddingServiceError(
                    f"Unexpected embedding shape: {embeddings.shape}. "
                    f"Expected: {expected_shape}."
                )

            if not np.isfinite(embeddings).all():
                raise EmbeddingServiceError(
                    "Embedding output contains NaN or infinity."
                )

            return embeddings.tolist()

        except EmbeddingServiceError:
            raise

        except Exception as exc:
            raise EmbeddingServiceError(
                "Failed to generate embeddings."
            ) from exc

    def encode_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for filing chunks.

        Document text is embedded without a query instruction.
        """
        validated = self._validate_texts(texts)
        return self._encode(validated)

    def encode_query(
        self,
        query: str,
    ) -> list[float]:
        """
        Generate an embedding for a retrieval query.

        BGE v1.5 uses a retrieval instruction for queries.
        """
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingServiceError(
                "Query must be a non-empty string."
            )

        instructed_query = (
            self.QUERY_INSTRUCTION + query.strip()
        )

        embeddings = self._encode([instructed_query])

        return embeddings[0]
