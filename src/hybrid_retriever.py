from typing import List, Dict

from src.bm25_retriever import BM25Retriever, load_chunks as load_bm25_chunks
from src.vector_retriever import VectorRetriever

class HybridRetriever:
    def __init__(self, bm25_weight: float = 0.5, vector_weight: float = 0.5):
        self.chunks = load_bm25_chunks()
        self.bm25 = BM25Retriever(self.chunks)
        self.vector = VectorRetriever()
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

    def normalize_scores(self, results: List[Dict], score_key: str) -> List[Dict]:
        if not results:
            return results

        scores = [r[score_key] for r in results]
        min_score = min(scores)
        max_score = max(scores)

        if max_score == min_score:
            for r in results:
                r["normalized_score"] = 1.0
            return results

        for r in results:
            r["normalized_score"] = (r[score_key] - min_score) / (max_score - min_score)

        return results

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        bm25_results = self.bm25.search(query, top_k=10)
        vector_results = self.vector.search(query, top_k=10)

        bm25_results = self.normalize_scores(bm25_results, "score")

        # For vector results, lower distance is better, so invert it first
        if vector_results:
            distances = [r["score"] for r in vector_results]
            min_d = min(distances)
            max_d = max(distances)

            for r in vector_results:
                if max_d == min_d:
                    r["normalized_score"] = 1.0
                else:
                    similarity = 1 - ((r["score"] - min_d) / (max_d - min_d))
                    r["normalized_score"] = similarity

        merged = {}

        for r in bm25_results:
            chunk_id = r["chunk_id"]
            merged[chunk_id] = {
                **r,
                "bm25_score": r["normalized_score"],
                "vector_score": 0.0,
            }

        for r in vector_results:
            chunk_id = r["chunk_id"]
            if chunk_id in merged:
                merged[chunk_id]["vector_score"] = r["normalized_score"]
            else:
                merged[chunk_id] = {
                    **r,
                    "bm25_score": 0.0,
                    "vector_score": r["normalized_score"],
                }

        final_results = []
        for chunk_id, item in merged.items():
            hybrid_score = (
                self.bm25_weight * item["bm25_score"]
                + self.vector_weight * item["vector_score"]
            )
            item["hybrid_score"] = hybrid_score
            final_results.append(item)

        final_results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return final_results[:top_k]


def main():
    retriever = HybridRetriever(bm25_weight=0.5, vector_weight=0.5)
    query = "What is the maximum fine for a GDPR violation?"
    results = retriever.search(query, top_k=5)

    print(f"Query: {query}")
    print("=" * 80)

    for i, result in enumerate(results, start=1):
        print(f"Rank {i}")
        print(f"Hybrid Score: {result['hybrid_score']:.4f}")
        print(f"BM25 Score: {result['bm25_score']:.4f}")
        print(f"Vector Score: {result['vector_score']:.4f}")
        print(f"Article: {result['article_number']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Preview: {result['text'][:400]}")
        print("-" * 80)


if __name__ == "__main__":
    main()