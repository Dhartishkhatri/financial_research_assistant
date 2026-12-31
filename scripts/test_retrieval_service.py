
from embeddings.embedding_service import EmbeddingService
from vector_store.chroma_store import ChromaStore
from services.retrieval_service import RetrievalService


def main():
    embedding_service = EmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
    )

    vector_store = ChromaStore(
        persist_directory="data/vector_db",
        collection_name="sec_filings",
        embedding_dimension=384,
    )

    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    results = retrieval_service.retrieve(
        query="What are Apple's major risk factors?",
        ticker="AAPL",
        top_k=5,
        form="10-K",
        item_number="1A",
    )

    print(f"\nRetrieved {len(results)} chunks\n")

    for index, result in enumerate(results, start=1):
        print("=" * 80)
        print(f"RESULT {index}")
        print("=" * 80)
        print(f"Ticker: {result.ticker}")
        print(f"Form: {result.form}")
        print(f"Item: {result.item_number}")
        print(f"Section: {result.section_title}")
        print(f"Similarity: {result.similarity:.4f}")
        print(f"Content:\n{result.content[:500]}\n")


if __name__ == "__main__":
    main()
