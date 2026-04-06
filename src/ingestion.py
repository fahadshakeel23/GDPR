import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import warnings

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

GDPR_URL = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679"

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def download_gdpr_html(
    url: str = GDPR_URL,
    output_file: Path = RAW_DIR / "gdpr.html",
) -> Path:
    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    response.raise_for_status()
    output_file.write_text(response.text, encoding="utf-8")
    print(f"Saved raw HTML to {output_file}")
    return output_file


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def extract_full_text(html_path: Path) -> str:
    html = html_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    text = text.replace("\r", "\n")
    text = clean_text(text)
    return text


def extract_articles_from_text(full_text: str) -> list[dict]:
    """
    Extract actual GDPR articles by matching headings that appear on their own line:
    Article 1
    Article 2
    ...
    and capturing text until the next article heading.
    """
    pattern = re.compile(r"(?m)^Article\s+(\d{1,3})\s*$")
    matches = list(pattern.finditer(full_text))

    articles = []
    if not matches:
        return articles

    for i, match in enumerate(matches):
        article_number = match.group(1)
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)

        block = full_text[start:end].strip()

        num = int(article_number)
        if not (1 <= num <= 99):
            continue

        articles.append(
            {
                "article_number": article_number,
                "title": f"Article {article_number}",
                "text": clean_text(block),
            }
        )

    return articles


def save_articles_json(
    articles: list[dict],
    output_file: Path = PROCESSED_DIR / "gdpr_articles.json",
) -> Path:
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    print(f"Saved structured articles to {output_file}")
    return output_file


def main():
    print("Starting GDPR ingestion...")

    html_path = download_gdpr_html()
    full_text = extract_full_text(html_path)
    articles = extract_articles_from_text(full_text)

    print(f"Extracted {len(articles)} unique articles")

    if not articles:
        raise ValueError("No articles were extracted. Check the HTML structure.")

    save_articles_json(articles)


if __name__ == "__main__":
    main()