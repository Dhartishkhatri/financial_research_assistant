
from pathlib import Path
from datetime import date

from schemas.filing_schemas import SECFiling
from ingestion.sec_filing_parser import SECFilingParser
from ingestion.filing_chunker import FilingChunker
from ingestion.filing_ingestion_service import FilingIngestionService
from embeddings.embedding_service import EmbeddingService
from vector_store.chroma_store import ChromaStore


def main():
    # 1. Locate the existing AAPL filing.
    filing_path = Path(
        r"C:\Users\Test\Desktop\financial_research_assistant"
        r"\data\filings\AAPL\0000320193-26-000026"
        r"\aapl-20260926.htm"
    )

    if not filing_path.is_file():
        raise FileNotFoundError(
            f"AAPL filing not found: {filing_path}"
        )

    # 2. Build filing metadata.
    filing = SECFiling(
        ticker="AAPL",
        cik="0000320193",
        form="10-K",
        filing_date=date(2026, 11, 3),
        report_date=date(2026, 9, 26),
        accession_number="0000320193-26-000026",
        primary_document="aapl-20260926.htm",
        filing_url=(
            "https://www.sec.gov/Archives/edgar/data/"
            "320193/000032019326000026/aapl-20260926.htm"
        ),
        local_path=str(filing_path),
    )

    # 3. Initialize pipeline components.
    print("Initializing filing parser...")
    parser = SECFilingParser()

    print("Initializing filing chunker...")
    chunker = FilingChunker()

    print("Loading embedding model...")
    embedding_service = EmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
    )

    print("Initializing ChromaDB...")
    vector_store = ChromaStore(
        persist_directory="data/vector_db",
        collection_name="sec_filings",
        embedding_dimension=384,
    )

    # 4. Connect the components.
    ingestion_service = FilingIngestionService(
        parser=parser,
        chunker=chunker,
        embedding_service=embedding_service,
        vector_store=vector_store,
        batch_size=32,
    )

    # 5. Run ingestion.
    print("\nStarting AAPL 10-K ingestion...")

    summary = ingestion_service.ingest_filing(filing)

    # 6. Display results.
    print("\n========== INGESTION SUMMARY ==========")
    print(f"Ticker:               {summary.ticker}")
    print(f"Form:                 {summary.form}")
    print(f"Accession:            {summary.accession_number}")
    print(f"Status:               {summary.status}")
    print(f"Total chunks:         {summary.total_chunks}")
    print(f"Embeddings generated: {summary.embeddings_generated}")
    print(f"Chunks stored:        {summary.chunks_stored}")
    print(f"Batches processed:    {summary.batches_processed}")
    print(f"Duration:             {summary.duration_seconds:.2f}s")
    print(f"ChromaDB total count: {vector_store.count()}")
    print("=======================================")


if __name__ == "__main__":
    main()
