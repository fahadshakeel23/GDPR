import json
from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter

INPUT_FILE = Path("data/processed/gdpr_articles.json")
OUTPUT_FILE = Path("data/processed/gdpr_chunks.json")


def load_articles() -> List[Dict]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE} not found. Run ingestion.py first.")

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def chunk_articles(
    articles: List[Dict],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []

    for article in articles:
        article_number = article["article_number"]
        title = article["title"]
        text = article["text"]

        split_chunks = splitter.split_text(text)

        for idx, chunk in enumerate(split_chunks, start=1):
            chunks.append(
                {
                    "chunk_id": f"article_{article_number}_chunk_{idx}",
                    "article_number": article_number,
                    "title": title,
                    "chunk_index": idx,
                    "text": chunk,
                }
            )

    return chunks


def save_chunks(chunks: List[Dict]) -> None:
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(chunks)} chunks to {OUTPUT_FILE}")


def main():
    articles = load_articles()
    chunks = chunk_articles(articles)

    print(f"Loaded {len(articles)} articles")
    print(f"Created {len(chunks)} chunks")
    print("-" * 80)

    for chunk in chunks[:5]:
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Article: {chunk['article_number']}")
        print(f"Preview: {chunk['text'][:300]}")
        print("-" * 80)

    save_chunks(chunks)


if __name__ == "__main__":
    main()