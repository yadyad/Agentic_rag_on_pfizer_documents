import json
from pathlib import Path
# from qdrant_client import QdrantClient
#
# client = QdrantClient(path="C:/Users/yadhu/vector_store")
# print(client.get_collections())
#client.delete_collection(collection_name="pfizer_documents")
#
from qdrant_client import QdrantClient,models
from sentence_transformers import SentenceTransformer
from config.base_config import get_config
# cfg = get_config()
client = QdrantClient(host="localhost", port=6333)
#
# model = SentenceTransformer(cfg.embedding.model)
# input_path =cfg.root_dir/"test/RAG_test/ground_truth.json"
# with input_path.open("r") as json_file:
#     data = json.load(json_file)
#
# print(data[0]["question"])

# res = vectors = model.encode(
#                 data[0]["question"],
#                 convert_to_numpy=True,
#                 normalize_embeddings=True,
#                 show_progress_bar=True,)
#
# response = client.retrieve(
#     collection_name="pfizer_documents",
#     ids=["753434092619a0e75be6481407e5e9cfaf2b0926befc6a7b4d0714833cf90807"],         # top_k (e.g., cfg.retrieval.top_k)
#     with_payload=True, # returns the stored text/metadata
# )
chunk_filter = models.Filter(
    must=[
        models.FieldCondition(
            key="chunk_id",
            match=models.MatchValue(value="753434092619a0e75be6481407e5e9cfaf2b0926befc6a7b4d0714833cf90807") # or an integer like 123
        )
    ]
)

# Option A: Fetch points directly without a vector search (scroll)
points, _ = client.scroll(
    collection_name="pfizer_documents",
    scroll_filter=chunk_filter,
    limit=10,
    with_payload=True,
    with_vectors=False
)
print(points)
# Access the results
for hit in response.points:
    print(f"ID: {hit.id} | Score: {hit.score:.4f} | Payload: {hit.payload}")
