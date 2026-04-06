import json
from pathlib import Path
from typing import List, Dict

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

INPUT_FILE = Path("data/processed/gdpr_chunks.json")
CHROMA_DIR = "data/chroma_db"


def load_chunks() -> List[Dict]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE} not found. Run chunking.py first.")

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_documents(chunks: List[Dict]) -> List[Document]:
    documents = []

    for chunk in chunks:
        documents.append(
            Document(
                page_content=chunk["text"],
                metadata={
                    "chunk_id": chunk["chunk_id"],
                    "article_number": chunk["article_number"],
                    "title": chunk["title"],
                    "chunk_index": chunk["chunk_index"],
                },
            )
        )

    return documents


def create_vectorstore(documents: List[Document]) -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vectorstore


def main():
    chunks = load_chunks()
    documents = build_documents(chunks)
    vectorstore = create_vectorstore(documents)

    print(f"Loaded {len(chunks)} chunks")
    print(f"Built {len(documents)} documents")
    print(f"Chroma DB saved at: {CHROMA_DIR}")

    results = vectorstore.similarity_search(
        "What is the maximum fine for a GDPR violation?",
        k=3
    )

    print("=" * 80)
    for i, doc in enumerate(results, start=1):
        print(f"Rank {i}")
        print(f"Article: {doc.metadata.get('article_number')}")
        print(f"Chunk ID: {doc.metadata.get('chunk_id')}")
        print(f"Preview: {doc.page_content[:400]}")
        print("-" * 80)


if __name__ == "__main__":
    main()