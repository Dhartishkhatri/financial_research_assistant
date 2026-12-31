import logging

from langchain_ollama import ChatOllama

from embeddings.embedding_service import EmbeddingService
from vector_store.chroma_store import ChromaStore

from services.retrieval_service import RetrievalService
from services.context_builder import ContextBuilder
from services.rag_service import RAGService, RAGServiceError


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


def main():

    ticker = "AAPL"

    question = (
        "What are Apple's major business risks, "
        "and how could they affect its long-term business performance?"
    )

    # --------------------------------------------------
    # 1. Initialize embedding service
    # --------------------------------------------------

    print("\nLoading embedding model...")

    embedding_service = EmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
    )

    # --------------------------------------------------
    # 2. Connect to existing ChromaDB
    # --------------------------------------------------

    print("Connecting to existing ChromaDB...")

    vector_store = ChromaStore(
        persist_directory="data/vector_db",
        collection_name="sec_filings",
        embedding_dimension=384,
    )

    total_chunks = vector_store.count()

    print(f"Total stored chunks: {total_chunks}")

    if total_chunks == 0:
        raise RuntimeError(
            "ChromaDB collection is empty. "
            "Run the filing ingestion script first."
        )

    # --------------------------------------------------
    # 3. Initialize retrieval service
    # --------------------------------------------------

    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    # --------------------------------------------------
    # 4. Initialize context builder
    # --------------------------------------------------

    context_builder = ContextBuilder(
        max_context_chars=18000,
    )

    # --------------------------------------------------
    # 5. Initialize Ollama LLM
    # --------------------------------------------------

    print("Initializing Qwen3:8b...")

    llm = ChatOllama(
        model="qwen3:8b",
        temperature=0,
    )

    # --------------------------------------------------
    # 6. Initialize RAG service
    # --------------------------------------------------

    rag_service = RAGService(
        retrieval_service=retrieval_service,
        context_builder=context_builder,
        llm=llm,
    )

    # --------------------------------------------------
    # 7. Generate answer
    # --------------------------------------------------

    print("\n========================================")
    print("QUESTION")
    print("========================================")
    print(question)

    print("\nGenerating research answer...")

    try:
        result = rag_service.answer_question(
            question=question,
            ticker=ticker,
            top_k=5,
            form="10-K",
            item_number="1A",
        )

    except RAGServiceError:
        logger.exception("Unable to generate research answer.")
        raise

    # --------------------------------------------------
    # 8. Display answer
    # --------------------------------------------------

    print("\n========================================")
    print("RAG RESEARCH ANSWER")
    print("========================================")

    print(result.answer)

    # --------------------------------------------------
    # 9. Display citation validation
    # --------------------------------------------------

    print("\n========================================")
    print("CITATION VALIDATION")
    print("========================================")

    print(
        "Validation passed:",
        result.citation_validation_passed,
    )

    print(
        "Cited evidence IDs:",
        result.cited_evidence_ids,
    )

    print(
        "Invalid citation IDs:",
        result.invalid_citation_ids,
    )

    print(
        "Insufficient evidence:",
        result.insufficient_evidence,
    )

    # --------------------------------------------------
    # 10. Display evidence references
    # --------------------------------------------------

    print("\n========================================")
    print("RETRIEVED EVIDENCE")
    print("========================================")

    for evidence in result.evidence:

        print(f"\nEvidence ID: {evidence.evidence_id}")
        print(f"Chunk ID: {evidence.chunk_id}")
        print(f"Ticker: {evidence.ticker}")
        print(f"Form: {evidence.form}")
        print(f"Filing date: {evidence.filing_date}")
        print(f"Item: {evidence.item_number}")
        print(f"Section: {evidence.section_title}")
        print(f"Similarity: {evidence.similarity:.4f}")
        print(f"Source URL: {evidence.source_url}")

    print("\n========================================")
    print("RAG EXECUTION COMPLETED")
    print("========================================")


if __name__ == "__main__":
    main()