import json
import re
from pathlib import Path
from typing import List, Dict

from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data/processed/gdpr_chunks.json"

def load_chunks():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE} not found. Run chunking.py first.")
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


class BM25Retriever:
    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks
        self.tokenized_corpus = [tokenize(chunk["text"]) for chunk in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        results = []
        for chunk, score in ranked:
            results.append(
                {
                    "score": float(score),
                    "chunk_id": chunk["chunk_id"],
                    "article_number": chunk["article_number"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                }
            )

        return results


def main():
    chunks = load_chunks()
    retriever = BM25Retriever(chunks)

    sample_query = "What is the maximum fine for a GDPR violation?"
    results = retriever.search(sample_query, top_k=5)

    print(f"Query: {sample_query}")
    print("=" * 80)

    for i, result in enumerate(results, start=1):
        print(f"Rank {i}")
        print(f"Score: {result['score']:.4f}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Article: {result['article_number']}")
        print(f"Preview: {result['text'][:400]}")
        print("-" * 80)


if __name__ == "__main__":
    main()