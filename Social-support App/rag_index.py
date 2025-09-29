# rag_index.py
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
import os

EMBED_MODEL = "all-MiniLM-L6-v2"  # small, fast
COLLECTION = "social_support_documents"

class RAGIndex:
    def __init__(self, qdrant_url="http://localhost:6333", api_key=None):
        self.model = SentenceTransformer(EMBED_MODEL)
        self.client = QdrantClient(url=qdrant_url, api_key=api_key)
        # create collection if not exists
        if COLLECTION not in [c.name for c in self.client.get_collections().collections]:
            self.client.recreate_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=self.model.get_sentence_embedding_dimension(), distance=Distance.COSINE)
            )

    def upsert_documents(self, docs):
        # docs: list of {"id": id, "text": text}
        points = []
        texts = [d["text"] for d in docs]
        embeds = self.model.encode(texts, show_progress_bar=False)
        for d, emb in zip(docs, embeds):
            points.append(PointStruct(id=d["id"], vector=emb.tolist(), payload={"text": d["text"]}))
        self.client.upsert(collection_name=COLLECTION, points=points)

    def query(self, query_text, top_k=3):
        q_emb = self.model.encode([query_text])[0]
        hits = self.client.search(collection_name=COLLECTION, query_vector=q_emb.tolist(), limit=top_k)
        return [{"id": h.id, "score": h.score, "text": h.payload.get("text")} for h in hits]