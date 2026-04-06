from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "data/chroma_db"


class VectorRetriever:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
        )

    def search(self, query: str, top_k: int = 5):
        results = self.vectorstore.similarity_search_with_score(query, k=top_k)

        formatted = []
        for doc, score in results:
            formatted.append(
                {
                    "score": float(score),
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "article_number": doc.metadata.get("article_number"),
                    "title": doc.metadata.get("title"),
                    "text": doc.page_content,
                }
            )

        return formatted


def main():
    retriever = VectorRetriever()
    query = "What is the maximum fine for a GDPR violation?"
    results = retriever.search(query, top_k=5)

    print(f"Query: {query}")
    print("=" * 80)

    for i, result in enumerate(results, start=1):
        print(f"Rank {i}")
        print(f"Score: {result['score']}")
        print(f"Article: {result['article_number']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Preview: {result['text'][:400]}")
        print("-" * 80)


if __name__ == "__main__":
    main()