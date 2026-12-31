from embeddings.embedding_service import EmbeddingService

service = EmbeddingService()

documents = [
    "Apple revenue increased due to strong iPhone sales.",
    "Microsoft reported growth in its cloud computing business.",
    "Apple operating margins improved during the fiscal year.",
]

document_vectors = service.encode_documents(documents)

query = "What caused Apple's revenue growth?"
query_vector = service.encode_query(query)

print("Model:", service.model_name)
print("Embedding dimension:", service.embedding_dimension)
print("Document count:", len(document_vectors))
print("Document vector dimension:", len(document_vectors[0]))
print("Query vector dimension:", len(query_vector))