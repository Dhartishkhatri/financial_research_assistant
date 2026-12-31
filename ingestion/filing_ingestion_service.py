
from datetime import datetime, timezone
import logging
from typing import Callable

from schemas.filing_schemas import SECFiling
from schemas.ingestion_schemas import IngestionSummary

from ingestion.sec_filing_parser import SECFilingParser
from ingestion.filing_chunker import FilingChunker

from embeddings.embedding_service import EmbeddingService
from vector_store.chroma_store import ChromaStore


logger = logging.getLogger(__name__)


class FilingIngestionError(Exception):
    """Raised when filing ingestion fails."""


class FilingIngestionService:
    """
    Coordinates the end-to-end SEC filing ingestion workflow.

    Pipeline:
        SEC filing
        -> parser
        -> chunker
        -> embedding service
        -> ChromaDB
    """

    def __init__(
        self,
        parser: SECFilingParser,
        chunker: FilingChunker,
        embedding_service: EmbeddingService,
        vector_store: ChromaStore,
        batch_size: int = 32,
        clock: Callable = lambda: datetime.now(timezone.utc),
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.parser = parser
        self.chunker = chunker
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.batch_size = batch_size
        self.clock = clock

    def ingest_filing(
        self,
        filing: SECFiling,
    ) -> IngestionSummary:
        """
        Parse, chunk, embed and store one SEC filing.

        Raises FilingIngestionError if any stage fails.

        Note:
        Storage is batch-based, not transactional. If a later
        batch fails, earlier batches may already be persisted.
        Re-running ingestion is safe because chunk IDs are
        deterministic and ChromaStore uses upsert().
        """

        started_at = self.clock()

        logger.info(
            "Starting filing ingestion: ticker=%s accession=%s",
            filing.ticker,
            filing.accession_number,
        )

        try:
            # Stage 1: Parse filing HTML.
            parsed_filing = self.parser.parse_filing(filing)

            # Stage 2: Split filing sections into chunks.
            chunks = self.chunker.chunk_filing(parsed_filing)

            total_chunks = len(chunks)

            if total_chunks == 0:
                completed_at = self.clock()

                logger.warning(
                    "Filing produced no chunks: ticker=%s accession=%s",
                    filing.ticker,
                    filing.accession_number,
                )

                return IngestionSummary(
                    ticker=filing.ticker,
                    accession_number=filing.accession_number,
                    form=filing.form,
                    status="EMPTY",
                    total_chunks=0,
                    embeddings_generated=0,
                    chunks_stored=0,
                    batches_processed=0,
                    started_at=started_at,
                    completed_at=completed_at,
                )

            embeddings_generated = 0
            chunks_stored = 0
            batches_processed = 0

            # Stage 3 and 4: Embed and persist in batches.
            for start in range(0, total_chunks, self.batch_size):
                batch_chunks = chunks[
                    start : start + self.batch_size
                ]

                batch_texts = [
                    chunk.content
                    for chunk in batch_chunks
                ]

                embeddings = (
                    self.embedding_service.encode_documents(
                        batch_texts
                    )
                )

                if len(embeddings) != len(batch_chunks):
                    raise FilingIngestionError(
                        "Embedding count does not match chunk count."
                    )

                embeddings_generated += len(embeddings)

                stored_count = self.vector_store.add_chunks(
                    batch_chunks,
                    embeddings,
                )

                if stored_count != len(batch_chunks):
                    raise FilingIngestionError(
                        "Vector store did not confirm all chunks."
                    )

                chunks_stored += stored_count
                batches_processed += 1

                logger.info(
                    "Processed batch %d: %d/%d chunks stored",
                    batches_processed,
                    chunks_stored,
                    total_chunks,
                )

            completed_at = self.clock()

            summary = IngestionSummary(
                ticker=filing.ticker,
                accession_number=filing.accession_number,
                form=filing.form,
                status="COMPLETED",
                total_chunks=total_chunks,
                embeddings_generated=embeddings_generated,
                chunks_stored=chunks_stored,
                batches_processed=batches_processed,
                started_at=started_at,
                completed_at=completed_at,
            )

            logger.info(
                "Filing ingestion completed: ticker=%s chunks=%d",
                filing.ticker,
                chunks_stored,
            )

            return summary

        except FilingIngestionError:
            raise

        except Exception as exc:
            logger.exception(
                "Filing ingestion failed: ticker=%s accession=%s",
                filing.ticker,
                filing.accession_number,
            )

            raise FilingIngestionError(
                f"Failed to ingest filing "
                f"{filing.ticker}/{filing.accession_number}."
            ) from exc
