
import logging

from embeddings.embedding_service import (
    EmbeddingService,
    EmbeddingServiceError,
)
from vector_store.chroma_store import ChromaStore, ChromaStoreError
from schemas.retrieval_schemas import RetrievedChunk


logger = logging.getLogger(__name__)


class RetrievalServiceError(Exception):
    """Raised when document retrieval fails."""


class RetrievalService:

    ALLOWED_FORMS = {"10-K", "10-Q"}

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaStore,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        ticker: str,
        top_k: int = 5,
        form: str | None = None,
        item_number: str | None = None,
    ) -> list[RetrievedChunk]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Ticker must be a non-empty string.")

        ticker = ticker.strip().upper()

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        if form is not None:
            form = form.strip().upper()
            if form not in self.ALLOWED_FORMS:
                raise ValueError(
                    f"Unsupported filing form: {form}"
                )

        if item_number is not None:
            item_number = item_number.strip().upper()
            if not item_number:
                raise ValueError("item_number cannot be empty.")

        try:
            query_embedding = self.embedding_service.encode_query(
                query.strip()
            )

            raw_results = self.vector_store.search(
                query_embedding=query_embedding,
                n_results=top_k,
                ticker=ticker,
                form=form,
                item_number=item_number,
            )

            retrieved_chunks = []

            for result in raw_results:
                metadata = result["metadata"]

                retrieved_chunks.append(
                    RetrievedChunk(
                        chunk_id=result["chunk_id"],
                        content=result["content"],
                        ticker=metadata["ticker"],
                        cik=metadata["cik"],
                        form=metadata["form"],
                        filing_date=metadata["filing_date"],
                        report_date=metadata.get("report_date"),
                        accession_number=metadata["accession_number"],
                        source_url=metadata["source_url"],
                        item_number=metadata["item_number"],
                        section_title=metadata["section_title"],
                        chunk_index=metadata["chunk_index"],
                        similarity=result["similarity"],
                        distance=result["distance"],
                    )
                )

            logger.info(
                "Retrieved %d chunks for ticker=%s",
                len(retrieved_chunks),
                ticker,
            )

            return retrieved_chunks

        except (EmbeddingServiceError, ChromaStoreError) as exc:
            logger.exception("Document retrieval failed")
            raise RetrievalServiceError(
                "Unable to retrieve filing documents."
            ) from exc
