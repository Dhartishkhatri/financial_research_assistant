
from pathlib import Path
from typing import Optional, Sequence

import chromadb
import numpy as np

from schemas.chunk_schemas import FilingChunk


class ChromaStoreError(Exception):
    """Raised when vector-store operations fail."""


class ChromaStore:
    """
    Persistent vector store for SEC filing chunks.

    Responsibilities:
    1. Store document chunks and their embeddings.
    2. Persist data locally using ChromaDB.
    3. Support metadata-filtered semantic retrieval.
    """

    DEFAULT_COLLECTION = "sec_filings"
    DEFAULT_EMBEDDING_DIMENSION = 384

    def __init__(
        self,
        persist_directory: str = "data/vector_db",
        collection_name: str = DEFAULT_COLLECTION,
        embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        client=None,
    ):
        if embedding_dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")

        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension

        try:
            self.persist_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            self.client = (
                client
                if client is not None
                else chromadb.PersistentClient(
                    path=str(self.persist_directory)
                )
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        except Exception as exc:
            raise ChromaStoreError(
                "Unable to initialize ChromaDB."
            ) from exc

    @staticmethod
    def _chunk_metadata(chunk: FilingChunk) -> dict:
        """
        Convert FilingChunk metadata into Chroma-compatible values.

        Chroma metadata supports strings, numbers and booleans,
        but not None or arbitrary Python objects.
        """

        metadata = {
            "ticker": chunk.ticker,
            "cik": chunk.cik,
            "form": chunk.form,
            "filing_date": chunk.filing_date.isoformat(),
            "accession_number": chunk.accession_number,
            "source_url": chunk.source_url,
            "item_number": chunk.item_number,
            "section_title": chunk.section_title,
            "chunk_index": chunk.chunk_index,
            "character_count": chunk.character_count,
        }

        if chunk.report_date is not None:
            metadata["report_date"] = (
                chunk.report_date.isoformat()
            )

        return metadata

    def _validate_embeddings(
        self,
        embeddings: Sequence[Sequence[float]],
        expected_count: int,
    ) -> list[list[float]]:

        if len(embeddings) != expected_count:
            raise ChromaStoreError(
                "Number of embeddings must match number of chunks."
            )

        vectors = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        expected_shape = (
            expected_count,
            self.embedding_dimension,
        )

        if vectors.shape != expected_shape:
            raise ChromaStoreError(
                f"Invalid embedding shape: {vectors.shape}. "
                f"Expected: {expected_shape}."
            )

        if not np.isfinite(vectors).all():
            raise ChromaStoreError(
                "Embeddings contain NaN or infinity."
            )

        return vectors.tolist()

    def add_chunks(
        self,
        chunks: Sequence[FilingChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """
        Store filing chunks and their precomputed embeddings.

        Uses upsert so repeated ingestion does not create duplicates.
        """

        if not chunks:
            return 0

        vectors = self._validate_embeddings(
            embeddings,
            expected_count=len(chunks),
        )

        ids = [chunk.chunk_id for chunk in chunks]

        if len(ids) != len(set(ids)):
            raise ChromaStoreError(
                "Duplicate chunk IDs found in input batch."
            )

        documents = [chunk.content for chunk in chunks]

        metadatas = [
            self._chunk_metadata(chunk)
            for chunk in chunks
        ]

        try:
            self.collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )

            return len(chunks)

        except Exception as exc:
            raise ChromaStoreError(
                "Failed to store filing chunks."
            ) from exc

    def search(
        self,
        query_embedding: Sequence[float],
        n_results: int = 5,
        ticker: Optional[str] = None,
        form: Optional[str] = None,
        item_number: Optional[str] = None,
    ) -> list[dict]:
        """
        Retrieve the most similar filing chunks.

        Optional filters restrict retrieval to specific metadata.
        """

        if n_results <= 0:
            raise ValueError("n_results must be positive.")

        vector = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if vector.shape != (self.embedding_dimension,):
            raise ChromaStoreError(
                "Query embedding has an invalid dimension."
            )

        if not np.isfinite(vector).all():
            raise ChromaStoreError(
                "Query embedding contains NaN or infinity."
            )

        filters = []

        if ticker:
            filters.append({"ticker": ticker.upper()})

        if form:
            filters.append({"form": form.upper()})

        if item_number:
            filters.append({"item_number": item_number})

        where = None

        if len(filters) == 1:
            where = filters[0]
        elif len(filters) > 1:
            where = {"$and": filters}

        try:
            results = self.collection.query(
                query_embeddings=[vector.tolist()],
                n_results=n_results,
                where=where,
                include=[
                    "documents",
                    "metadatas",
                    "distances",
                ],
            )

            ids = results["ids"][0]
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            retrieved = []

            for chunk_id, document, metadata, distance in zip(
                ids,
                documents,
                metadatas,
                distances,
            ):
                retrieved.append(
                    {
                        "chunk_id": chunk_id,
                        "content": document,
                        "metadata": metadata,
                        "distance": float(distance),
                        "similarity": 1.0 - float(distance),
                    }
                )

            return retrieved

        except Exception as exc:
            raise ChromaStoreError(
                "Failed to retrieve filing chunks."
            ) from exc

    def count(self) -> int:
        """Return the number of records in the collection."""

        try:
            return self.collection.count()
        except Exception as exc:
            raise ChromaStoreError(
                "Unable to count stored chunks."
            ) from exc
