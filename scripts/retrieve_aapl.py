
from embeddings.embedding_service import EmbeddingService
from vector_store.chroma_store import ChromaStore


def retrieve_documents(
    question: str,
    embedding_service: EmbeddingService,
    vector_store: ChromaStore,
    top_k: int = 5,
):
    # 1. Convert the natural-language question into an embedding.
    query_embedding = embedding_service.encode_query(question)

    # 2. Search ChromaDB using cosine similarity.
    results = vector_store.search(
        query_embedding=query_embedding,
        n_results=top_k,
        ticker="AAPL",
        form="10-K",
        item_number="1A",
    )

    return results


def main():
    print("Loading embedding model...")

    embedding_service = EmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
    )

    print("Connecting to ChromaDB...")

    vector_store = ChromaStore(
        persist_directory="data/vector_db",
        collection_name="sec_filings",
        embedding_dimension=384,
    )

    question = (
        "What are the major risk factors that Apple "
        "identifies in its annual filing?"
    )

    print(f"\nQuestion: {question}")
    print("\nSearching SEC filing...\n")

    results = retrieve_documents(
        question=question,
        embedding_service=embedding_service,
        vector_store=vector_store,
        top_k=5,
    )

    if not results:
        print("No relevant documents found.")
        return

    for index, result in enumerate(results, start=1):
        metadata = result["metadata"]

        print("=" * 90)
        print(f"RESULT #{index}")
        print("=" * 90)

        print(f"Ticker:       {metadata.get('ticker')}")
        print(f"Form:         {metadata.get('form')}")
        print(f"Filing date:  {metadata.get('filing_date')}")
        print(f"Item:         {metadata.get('item_number')}")
        print(f"Section:      {metadata.get('section_title')}")
        print(f"Accession:    {metadata.get('accession_number')}")
        print(f"Similarity:   {result.get('similarity', 0):.4f}")

        print("\nContent:\n")
        print(result["content"])
        print("\n")


if __name__ == "__main__":
    main()
