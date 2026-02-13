"""
Personne 1 — Scraper for Jumia.ma (real e-commerce data).
Collects products from Laptops, Phones, Tablets, TVs, Headphones and Cameras
categories using search queries with pagination.
Output: data/products.csv  (name, category, brand, price, old_price, discount,
                             rating, num_reviews, description)
"""

import argparse
import csv
import os
import re
import time

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.jumia.ma/catalog/"

# Search queries mapped to clean category names.
# Multiple queries per category to maximise coverage.
CATEGORIES = {
    "Laptops":    {"queries": ["laptop", "pc+portable", "ordinateur+portable"]},
    "Phones":     {"queries": ["smartphone", "telephone+portable", "iphone"]},
    "Tablets":    {"queries": ["tablette+tactile", "ipad", "tablette+android"]},
    "TVs":        {"queries": ["smart+tv", "televiseur", "tv+4k"]},
    "Headphones": {"queries": ["casque+bluetooth", "ecouteurs+sans+fil", "airpods"]},
    "Cameras":    {"queries": ["camera+surveillance", "webcam", "camera+sport"]},
}

MAX_PAGES = 10  # Up to 10 pages per category (40 products/page)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
})


def fetch(url: str, retries: int = 3, timeout: int = 20) -> str | None:
    """Fetch URL with automatic retries."""
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.text
        except requests.exceptions.RequestException as e:
            print(f"      ⚠ Attempt {attempt+1}/{retries} failed: {e}")
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    return None


def parse_rating_reviews(text: str) -> tuple[float, int]:
    """Parse '4.2 out of 5(35)' → (4.2, 35)."""
    if not text:
        return 0.0, 0
    # Match patterns like "4.2 out of 5(35)" or "4.2 out of 5 (35)"
    m = re.search(r"([\d.]+)\s*out\s*of\s*5\s*\((\d+)\)", text)
    if m:
        return float(m.group(1)), int(m.group(2))
    return 0.0, 0


def parse_price(text: str) -> float:
    """Parse '5,500.00 Dhs' → 5500.0."""
    if not text:
        return 0.0
    cleaned = re.sub(r"[^\d.]", "", text.replace(",", ""))
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def scrape_page(url: str, category: str) -> list[dict]:
    """Parse a single Jumia listing page and return product dicts."""
    html = fetch(url)
    if html is None:
        return []

    soup = BeautifulSoup(html, "lxml")
    products = []

    for card in soup.select("article.prd"):
        # ── Extract from GA4 data attributes (on the wishlist button) ──
        wl_btn = card.select_one("a[data-ga4-item_name]")
        if not wl_btn:
            continue

        ga4_name = wl_btn.get("data-ga4-item_name", "").strip()
        ga4_brand = wl_btn.get("data-ga4-item_brand", "").strip()

        # ── Visible price elements ──
        price_el = card.select_one("div.prc")
        price = parse_price(price_el.text) if price_el else 0.0

        old_price_el = card.select_one("div.old")
        old_price = parse_price(old_price_el.text) if old_price_el else 0.0

        discount_el = card.select_one("div.bdg._dsct")
        discount_pct = 0
        if discount_el:
            m = re.search(r"(\d+)", discount_el.text)
            discount_pct = int(m.group(1)) if m else 0

        # ── Rating & reviews ──
        rev_el = card.select_one("div.rev")
        rating, num_reviews = parse_rating_reviews(rev_el.text if rev_el else "")

        # ── Product name (fallback to h3.name if GA4 is empty) ──
        if not ga4_name:
            name_el = card.select_one("h3.name")
            ga4_name = name_el.text.strip() if name_el else ""

        # ── Description: use the product name + brand as description ──
        description = ga4_name

        if not ga4_name or price <= 0:
            continue

        products.append({
            "name": ga4_name,
            "category": category,
            "brand": ga4_brand if ga4_brand else "Generic",
            "description": description,
            "price": price,
            "old_price": old_price,
            "discount": discount_pct,
            "rating": rating,
            "num_reviews": num_reviews,
        })

    return products


def has_next_page(html: str) -> bool:
    """Check if there's a next page link."""
    soup = BeautifulSoup(html, "lxml")
    next_link = soup.select_one("a[aria-label='Page suivante']")
    if next_link:
        return True
    # Also check for numbered page links
    pages = soup.select("a.pg")
    return len(pages) > 0


def scrape_category(cat_name: str, config: dict) -> list[dict]:
    """Scrape all pages of a category (multiple queries)."""
    queries = config["queries"]
    all_products = []
    seen_names = set()

    for query in queries:
        print(f"  query: {query}")
        for page in range(1, MAX_PAGES + 1):
            url = f"{BASE_URL}?q={query}&page={page}"
            print(f"    page {page}: {url}")

            html = fetch(url)
            if html is None:
                break

            soup = BeautifulSoup(html, "lxml")
            cards = soup.select("article.prd")
            if not cards:
                print(f"    → No more products, stopping.")
                break

            products = scrape_page(url, cat_name)

            # Deduplicate by name
            new_count = 0
            for p in products:
                if p["name"] not in seen_names:
                    seen_names.add(p["name"])
                    all_products.append(p)
                    new_count += 1

            print(f"    → {new_count} new products (total: {len(all_products)})")

            # Check for next page
            next_link = soup.select_one("a[aria-label='Page suivante']")
            if not next_link:
                print(f"    → Last page reached.")
                break

            time.sleep(0.5)  # Be polite

    return all_products


def main():
    global MAX_PAGES
    parser = argparse.ArgumentParser(description="Jumia.ma scraper")
    parser.add_argument("--out", default="data/products.csv", help="Output CSV path")
    parser.add_argument("--max-pages", type=int, default=MAX_PAGES, help="Max pages per category")
    args = parser.parse_args()

    MAX_PAGES = args.max_pages

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    all_products = []
    for cat_name, config in CATEGORIES.items():
        print(f"\nScraping {cat_name} ...")
        products = scrape_category(cat_name, config)
        all_products.extend(products)
        print(f"  → {len(products)} {cat_name} collected\n")

    # Write CSV
    fieldnames = ["name", "category", "brand", "description", "price",
                  "old_price", "discount", "rating", "num_reviews"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_products)

    # Print summary
    print(f"\n{'='*50}")
    print(f"✅ Done! {len(all_products)} products saved to {args.out}")
    print(f"{'='*50}")
    from collections import Counter
    cat_counts = Counter(p["category"] for p in all_products)
    for cat, count in cat_counts.most_common():
        print(f"  {cat}: {count}")
    rated = sum(1 for p in all_products if p["rating"] > 0)
    print(f"\n  Products with ratings: {rated}/{len(all_products)} ({rated/len(all_products)*100:.0f}%)")


if __name__ == "__main__":
    main()
