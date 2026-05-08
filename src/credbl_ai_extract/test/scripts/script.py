from dotenv import load_dotenv
import os
from qdrant_client import QdrantClient
load_dotenv(".env")
client = QdrantClient(
    url=os.getenv("CREDBL_VECTORDB_URL"),
    api_key=os.getenv("QDRANT_API_KEY") or None,
)
collection = os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks")
info = client.get_collection(collection)
print("=== ENV ===")
print("CREDBL_QDRANT_HYBRID:", os.getenv("CREDBL_QDRANT_HYBRID"))
print("CREDBL_RAG_HYBRID:", os.getenv("CREDBL_RAG_HYBRID"))
print("CREDBL_QDRANT_SPARSE_MODEL:", os.getenv("CREDBL_QDRANT_SPARSE_MODEL"))
print()
print("=== COLLECTION CONFIG ===")
print("vectors:", info.config.params.vectors)
print("sparse_vectors:", info.config.params.sparse_vectors)
print()
pts, _ = client.scroll(collection_name=collection, limit=1, with_vectors=True, with_payload=False)
if pts:
    v = pts[0].vector
    print("=== SAMPLE POINT VECTOR SHAPE ===")
    print("type:", type(v).__name__)
    print("value:", v if not isinstance(v, dict) else {k: type(val).__name__ for k, val in v.items()})
else:
    print("No points in collection.")