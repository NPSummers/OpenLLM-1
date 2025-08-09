import argparse
import pathlib
from typing import List

import trafilatura
from trafilatura.sitemaps import sitemap_search


def read_urls(urls_file: pathlib.Path) -> List[str]:
    with urls_file.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]


def fetch_url(url: str) -> str:
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return ""
    extracted = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
    return extracted or ""


def main():
    parser = argparse.ArgumentParser(description="Fetch and save raw text from URLs.")
    parser.add_argument("--urls", type=str, required=True, help="Path to a text file containing URLs, one per line")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory to save raw text files")
    parser.add_argument("--sitemap", action="store_true", help="Treat input as base URLs to expand via sitemap crawling")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    urls = read_urls(pathlib.Path(args.urls))
    all_urls: List[str] = []
    if args.sitemap:
        for base in urls:
            try:
                expanded = list(sitemap_search(base))
                all_urls.extend(expanded)
            except Exception:
                continue
    else:
        all_urls = urls

    for idx, url in enumerate(all_urls):
        text = fetch_url(url)
        if not text:
            continue
        file_path = out_dir / f"doc_{idx:06d}.txt"
        file_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()


