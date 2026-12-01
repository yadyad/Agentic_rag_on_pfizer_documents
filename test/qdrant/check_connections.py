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
cfg = get_config()
client = QdrantClient(host="localhost", port=6333)

model = SentenceTransformer(cfg.embedding.model)
input_path =cfg.root_dir/"test/RAG_test/ground_truth.json"
with input_path.open("r") as json_file:
    data = json.load(json_file)

print(data[0]["question"])

res = vectors = model.encode(
                data[0]["question"],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,)

response = client.query_points(
    collection_name="pfizer_documents",
    query=res,
    limit=20,          # top_k (e.g., cfg.retrieval.top_k)
    with_payload=True, # returns the stored text/metadata
)

# Access the results
for hit in response.points:
    print(f"ID: {hit.id} | Score: {hit.score:.4f} | Payload: {hit.payload}")
