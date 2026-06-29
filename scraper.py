import re
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from crewai.tools import tool


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def domain_of(url: str) -> str:
    try:
        netloc = urlparse(url).netloc
        return netloc.replace("www.", "") or url
    except Exception:
        return url


def scrape_url(url: str, max_chars: int = 8000) -> str:
    """Fetch a URL and return cleaned, meaningful text content."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
    except Exception as e:
        return f"[ERROR fetching {url}: {e}]"

    soup = BeautifulSoup(resp.text, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()

    parts: list[str] = []

    title = soup.find("title")
    if title and title.get_text(strip=True):
        parts.append(f"TITLE: {title.get_text(strip=True)}")

    meta_desc = soup.find("meta", attrs={"name": "description"})
    if meta_desc and meta_desc.get("content"):
        parts.append(f"META: {meta_desc['content'].strip()}")

    for level in ("h1", "h2", "h3"):
        for h in soup.find_all(level):
            text = h.get_text(" ", strip=True)
            if text:
                parts.append(f"{level.upper()}: {text}")

    for p in soup.find_all(["p", "li"]):
        text = p.get_text(" ", strip=True)
        if text and len(text) > 30:
            parts.append(text)

    body = "\n".join(parts)
    body = re.sub(r"\n{3,}", "\n\n", body)
    body = re.sub(r"[ \t]{2,}", " ", body)

    if len(body) > max_chars:
        body = body[:max_chars] + "\n...[truncated]"

    return body


@tool("scrape_website")
def scrape_website_tool(url: str) -> str:
    """Scrape a single competitor URL and return cleaned text content
    including title, meta description, headings, paragraphs, and list items.
    Input must be a single URL string."""
    url = url.strip().strip('"').strip("'")
    content = scrape_url(url)
    return f"=== {domain_of(url)} ({url}) ===\n{content}"


def scrape_many(urls: list[str]) -> dict[str, str]:
    """Scrape multiple URLs and return a dict of domain -> content."""
    out: dict[str, str] = {}
    for u in urls:
        u = u.strip()
        if not u:
            continue
        out[domain_of(u)] = scrape_url(u)
    return out
