from src.bm25_retriever import BM25Retriever, load_chunks
from src.vector_retriever import VectorRetriever
from src.hybrid_retriever import HybridRetriever

EVAL_SET = [
    {
        "query": "What is the maximum fine for a GDPR violation?",
        "expected_articles": ["83"],
    },
    {
        "query": "What does GDPR say about the right to be forgotten?",
        "expected_articles": ["17"],
    },
    {
        "query": "What are the lawful bases for processing personal data under GDPR?",
        "expected_articles": ["6"],
    },
    {
        "query": "What is the role of a Data Protection Officer?",
        "expected_articles": ["37", "38", "39"],
    },
    {
        "query": "What constitutes valid consent under GDPR?",
        "expected_articles": ["4", "7"],
    },
]


def hit_at_k(results, expected_articles, k=5):
    top_k = results[:k]
    return any(r["article_number"] in expected_articles for r in top_k)


def main():
    chunks = load_chunks()
    bm25 = BM25Retriever(chunks)
    vector = VectorRetriever()
    hybrid = HybridRetriever()

    bm25_hits = 0
    vector_hits = 0
    hybrid_hits = 0

    for item in EVAL_SET:
        query = item["query"]
        expected_articles = item["expected_articles"]

        bm25_results = bm25.search(query, top_k=5)
        vector_results = vector.search(query, top_k=5)
        hybrid_results = hybrid.search(query, top_k=5)

        bm25_hit = hit_at_k(bm25_results, expected_articles, 5)
        vector_hit = hit_at_k(vector_results, expected_articles, 5)
        hybrid_hit = hit_at_k(hybrid_results, expected_articles, 5)

        bm25_hits += int(bm25_hit)
        vector_hits += int(vector_hit)
        hybrid_hits += int(hybrid_hit)

        print("=" * 80)
        print(f"Query: {query}")
        print(f"Expected Articles: {expected_articles}")
        print(f"BM25 Hit@5: {bm25_hit}")
        print(f"Vector Hit@5: {vector_hit}")
        print(f"Hybrid Hit@5: {hybrid_hit}")

    total = len(EVAL_SET)
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print(f"BM25 Hit@5: {bm25_hits}/{total} = {bm25_hits/total:.2f}")
    print(f"Vector Hit@5: {vector_hits}/{total} = {vector_hits/total:.2f}")
    print(f"Hybrid Hit@5: {hybrid_hits}/{total} = {hybrid_hits/total:.2f}")


if __name__ == "__main__":
    main()