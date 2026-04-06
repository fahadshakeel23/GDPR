import json
from pathlib import Path

INPUT_FILE = Path("data/processed/gdpr_articles.json")
PREVIEW_FILE = Path("data/processed/gdpr_articles_preview.txt")


def load_articles() -> list[dict]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE} not found. Run ingestion.py first.")

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_articles(articles: list[dict]) -> None:
    print(f"Total extracted articles: {len(articles)}")
    print("-" * 80)

    for article in articles[:5]:
        print(f"Article Number: {article['article_number']}")
        print(f"Title: {article['title']}")
        print(f"Text Preview: {article['text'][:500]}")
        print("-" * 80)


def save_preview_file(articles: list[dict]) -> None:
    with PREVIEW_FILE.open("w", encoding="utf-8") as f:
        for article in articles[:10]:
            f.write(f"Article Number: {article['article_number']}\n")
            f.write(f"Title: {article['title']}\n")
            f.write(f"Text Preview: {article['text'][:700]}\n")
            f.write("-" * 80 + "\n")

    print(f"Saved preview file to {PREVIEW_FILE}")


def main():
    articles = load_articles()
    validate_articles(articles)
    save_preview_file(articles)


if __name__ == "__main__":
    main()