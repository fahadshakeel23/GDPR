from fastapi import FastAPI
from pydantic import BaseModel

from src.hybrid_retriever import HybridRetriever

app = FastAPI(title="GDPR RAG QA System")

retriever = HybridRetriever()


class QueryRequest(BaseModel):
    query: str


@app.get("/")
def home():
    return {"message": "GDPR RAG API is running"}


@app.post("/query")
def query_gdpr(request: QueryRequest):
    results = retriever.search(request.query, top_k=3)

    context = "\n\n".join([r["text"] for r in results])

    answer = {
        "query": request.query,
        "top_articles": [
            {
                "article": r["article_number"],
                "chunk_id": r["chunk_id"],
                "preview": r["text"][:200],
            }
            for r in results
        ],
        "context_used": context[:1000],
    }

    return answer