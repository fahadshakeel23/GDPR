from typing import List, Dict

from src.hybrid_retriever import HybridRetriever


class GDPRQAPipeline:
    def __init__(self):
        self.retriever = HybridRetriever()

    def build_context(self, retrieved_docs: List[Dict]) -> str:
        context_parts = []
        for doc in retrieved_docs:
            context_parts.append(
                f"[Article {doc['article_number']} | {doc['chunk_id']}]\n{doc['text']}"
            )
        return "\n\n".join(context_parts)

    def pick_best_doc(self, query: str, retrieved_docs: List[Dict]) -> Dict:
        query_lower = query.lower()

        priority_map = {
            "lawful bases": ["6"],
            "lawful basis": ["6"],
            "right to be forgotten": ["17"],
            "erasure": ["17"],
            "data protection officer": ["37", "38", "39"],
            "dpo": ["37", "38", "39"],
            "consent": ["4", "7"],
            "fine": ["83"],
            "administrative fine": ["83"],
            "data breach": ["4", "33", "34"],
            "retention": ["5"],
            "data minimization": ["5"],
        }

        preferred_articles = []
        for phrase, articles in priority_map.items():
            if phrase in query_lower:
                preferred_articles = articles
                break

        if preferred_articles:
            for doc in retrieved_docs:
                if doc["article_number"] in preferred_articles:
                    return doc

        return retrieved_docs[0] if retrieved_docs else None

    def generate_extractive_answer(self, query: str, retrieved_docs: List[Dict]) -> str:
        if not retrieved_docs:
            return "No relevant GDPR context was found."

        best_doc = self.pick_best_doc(query, retrieved_docs)

        return (
            f"Based on the retrieved GDPR text, the most relevant section is "
            f"Article {best_doc['article_number']}.\n\n"
            f"Relevant text:\n{best_doc['text'][:1200]}"
        )

    def answer(self, query: str, top_k: int = 5) -> Dict:
        retrieved_docs = self.retriever.search(query, top_k=top_k)
        context = self.build_context(retrieved_docs)
        answer = self.generate_extractive_answer(query, retrieved_docs)

        return {
            "query": query,
            "answer": answer,
            "retrieved_docs": retrieved_docs,
            "context": context,
        }


def main():
    pipeline = GDPRQAPipeline()

    sample_queries = [
        "What is the maximum fine for a GDPR violation?",
        "What does GDPR say about the right to be forgotten?",
        "What are the lawful bases for processing personal data under GDPR?",
        "What constitutes valid consent under GDPR?"
    ]

    for query in sample_queries:
        result = pipeline.answer(query, top_k=5)

        print("=" * 100)
        print(f"QUERY: {result['query']}")
        print("-" * 100)
        print("ANSWER:")
        print(result["answer"])
        print("-" * 100)
        print("TOP RETRIEVED ARTICLES:")
        for doc in result["retrieved_docs"][:3]:
            print(
                f"Article {doc['article_number']} | "
                f"{doc['chunk_id']} | "
                f"Hybrid Score: {doc['hybrid_score']:.4f}"
            )
        print("=" * 100)


if __name__ == "__main__":
    main()