"""Turn a plain-language requirement (Arabic or English) into public datasets that can be loaded.

Only the search words leave the computer. Downloads are limited to three known sources,
capped in size, and parsed as data (CSV, Parquet or JSON), never executed.
"""
from __future__ import annotations

import json
import re
from urllib.parse import quote, urlencode, urlparse

import pandas as pd
import requests

from .loading import load_data

ALLOWED_HOSTS = ("huggingface.co", "datasets-server.huggingface.co", "archive.ics.uci.edu", "api.worldbank.org")
MAX_BYTES = 50 * 1024 * 1024
TIMEOUT = 30

# Arabic words (matched as substrings, so prefixes such as "ال" do not matter) -> English search word.
ARABIC = {
    "عملاء": "customer", "عميل": "customer", "زبائن": "customer", "تسرب": "churn", "مبيعات": "sales",
    "متجر": "retail", "تجزئة": "retail", "تسويق": "marketing", "تقييمات": "reviews", "مراجعات": "reviews",
    "منتج": "product", "اسعار": "price", "سعر": "price", "عقار": "housing", "بيوت": "housing",
    "شقق": "housing", "سيارات": "car", "سيارة": "car", "عربية ": "car", "عربيات": "car", "صحة": "health", "طبي": "medical", "مستشفى": "medical", "مرض": "disease",
    "قلب": "heart", "سكر": "diabetes", "سرطان": "cancer", "بنك": "bank", "بنوك": "bank", "قروض": "loan", "قرض": "loan",
    "احتيال": "fraud", "ائتمان": "credit", "تأمين": "insurance", "موظف": "employee", "مرتبات": "salary",
    "رواتب": "salary", "وظائف": "job", "طلاب": "student", "تعليم": "education", "طقس": "weather",
    "طاقة": "energy", "زراعة": "agriculture", "محاصيل": "crop", "سياحة": "tourism", "فنادق": "hotel",
    "طيران": "airline", "مطاعم": "restaurant", "أفلام": "movie", "افلام": "movie", "رياضة": "sports",
    "كورة": "football", "مرور": "traffic", "حوادث": "accident",
}
STOPWORDS = set("""a an the i we you need want looking look for find get me my our data dataset datasets about of
on in to with and or project please can some any that this is are be predict prediction analysis analyze build
model from""".split())

# World Bank indicators: keywords (English and Arabic) -> (code, title).
INDICATORS = (
    (("population", "سكان"), "SP.POP.TOTL", "Population, total"),
    (("gdp", "economy", "الناتج", "اقتصاد"), "NY.GDP.MKTP.CD", "GDP (current US$)"),
    (("capita", "income", "دخل"), "NY.GDP.PCAP.CD", "GDP per capita (current US$)"),
    (("inflation", "تضخم"), "FP.CPI.TOTL.ZG", "Inflation, consumer prices (annual %)"),
    (("unemployment", "بطالة"), "SL.UEM.TOTL.ZS", "Unemployment (% of labour force)"),
    (("internet", "انترنت", "إنترنت"), "IT.NET.USER.ZS", "Individuals using the Internet (%)"),
    (("expectancy", "العمر"), "SP.DYN.LE00.IN", "Life expectancy at birth (years)"),
    (("literacy", "أمية", "امية"), "SE.ADT.LITR.ZS", "Adult literacy rate (%)"),
    (("tourism", "سياحة"), "ST.INT.ARVL", "International tourism, arrivals"),
    (("exports", "صادرات"), "NE.EXP.GNFS.CD", "Exports of goods and services (US$)"),
    (("co2", "emissions", "انبعاثات"), "EN.GHG.CO2.MT.CE.AR5", "CO2 emissions (Mt)"),
)
COUNTRIES = {"egypt": "EGY", "مصر": "EGY", "saudi": "SAU", "سعودي": "SAU", "emirates": "ARE", "uae": "ARE",
             "الامارات": "ARE", "الإمارات": "ARE", "germany": "DEU", "ألمانيا": "DEU", "المانيا": "DEU",
             "usa": "USA", "united states": "USA", "أمريكا": "USA", "امريكا": "USA", "jordan": "JOR",
             "الأردن": "JOR", "الاردن": "JOR", "morocco": "MAR", "المغرب": "MAR"}


def keywords(requirement: str) -> list[str]:
    text = requirement.lower()
    found = [english for arabic, english in ARABIC.items() if arabic in text]
    found += [w for w in re.findall(r"[a-z][a-z0-9\-]{2,}", text) if w not in STOPWORDS]
    return list(dict.fromkeys(found))[:6]


def claude_keywords(requirement: str, client) -> list[str]:
    """Let Claude turn a described project into search words. Only the description is sent."""
    response = client.beta.messages.create(
        model="claude-opus-5-5", max_tokens=16000,
        system="Reply with 2 to 4 short English dataset search words for the project described, "
               "most important first, comma separated, nothing else.",
        messages=[{"role": "user", "content": requirement}],
        betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    text = "".join(block.text for block in response.content if block.type == "text")
    words = [w.strip().lower() for w in text.split(",")]
    return [w for w in words if re.fullmatch(r"[a-z0-9][a-z0-9 \-]{1,30}", w)][:4]


def _check(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"Blocked download from an unknown address: {parsed.hostname}")
    return url


def _download(url: str) -> bytes:
    with requests.get(_check(url), timeout=TIMEOUT, stream=True) as response:
        response.raise_for_status()
        chunks, size = [], 0
        for chunk in response.iter_content(1 << 16):
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError("The dataset is larger than 50 MB.")
            chunks.append(chunk)
    return b"".join(chunks)


def _json(url: str, fetch=None):
    return json.loads((fetch or _download)(url))


def _hugging_face(word: str, fetch) -> list[dict]:
    query = urlencode({"search": word, "limit": 8, "sort": "downloads", "full": "true"})
    results = []
    for item in _json(f"https://huggingface.co/api/datasets?{query}", fetch):
        if item.get("gated") or item.get("private"):
            continue
        card = item.get("cardData") or {}
        description = " ".join((item.get("description") or "").split())[:220]
        results.append({"source": "Hugging Face", "id": item["id"], "title": item["id"],
                        "description": description, "license": str(card.get("license") or "not stated"),
                        "url": f"https://huggingface.co/datasets/{item['id']}"})
    return results


def _uci(word: str, fetch) -> list[dict]:
    reply = _json(f"https://archive.ics.uci.edu/api/datasets/list?{urlencode({'search': word})}", fetch)
    return [{"source": "UCI", "id": str(item["id"]), "title": item["name"], "description": "",
             "license": "see the dataset page", "url": f"https://archive.ics.uci.edu/dataset/{item['id']}"}
            for item in reply.get("data", [])[:8]]


def _world_bank(requirement: str) -> list[dict]:
    text = requirement.lower()
    country = next((code for name, code in COUNTRIES.items() if name in text), "all")
    return [{"source": "World Bank", "id": f"{country}/{code}",
             "title": f"{title} — {'all countries' if country == 'all' else country}",
             "description": "Yearly official statistics.", "license": "CC BY 4.0",
             "url": f"https://data.worldbank.org/indicator/{code}"}
            for words, code, title in INDICATORS if any(w in text for w in words)]


def search(requirement: str, words: list[str] | None = None, fetch=None) -> tuple[list[dict], list[str]]:
    """Return (datasets ranked by how many requirement words they mention, sources that failed)."""
    words = words or keywords(requirement)
    found = {("World Bank", r["id"]): r for r in _world_bank(requirement)}
    failed = []
    for name, source in (("Hugging Face", _hugging_face), ("UCI", _uci)):
        for word in words[:3]:
            try:
                for item in source(word, fetch):
                    found.setdefault((item["source"], item["id"]), item)
            except (requests.RequestException, ValueError, KeyError, TypeError):
                failed.append(name)
                break

    def score(item):
        text = f"{item['title']} {item['description']}".lower()
        return sum(word in text for word in words) + (2 if item["source"] == "World Bank" else 0)

    return sorted(found.values(), key=score, reverse=True)[:12], failed


def load(item: dict, fetch=None) -> tuple[pd.DataFrame, str]:
    """Download one search result and return (data, file name)."""
    fetch = fetch or _download
    source, key = item["source"], item["id"]
    if source == "World Bank":
        country, code = key.split("/")
        reply = _json(f"https://api.worldbank.org/v2/country/{country}/indicator/{code}"
                      "?format=json&per_page=20000", fetch)
        if len(reply) < 2 or not reply[1]:
            raise ValueError("The World Bank returned no values for this indicator.")
        rows = [{"country": r["country"]["value"], "year": int(r["date"]), "value": r["value"]}
                for r in reply[1] if r["value"] is not None]
        return pd.DataFrame(rows).sort_values(["country", "year"], ignore_index=True), f"{code}_{country}.csv"
    if source == "UCI":
        info = _json(f"https://archive.ics.uci.edu/api/dataset?{urlencode({'id': key})}", fetch)["data"]
        if not info.get("data_url"):
            raise ValueError("UCI has no ready CSV for this one. Open its page and download it by hand.")
        name = f"uci_{key}.csv"
        return load_data(fetch(_check(info["data_url"])), name), name
    if source == "Hugging Face":
        reply = _json(f"https://datasets-server.huggingface.co/parquet?dataset={quote(key, safe='/')}", fetch)
        files = reply.get("parquet_files") or []
        if not files:
            raise ValueError("This dataset has no table version. Try another result.")
        chosen = next((f for f in files if f.get("split") == "train"), files[0])
        if chosen.get("size", 0) > MAX_BYTES:
            raise ValueError("The dataset is larger than 50 MB.")
        name = f"{key.split('/')[-1]}.parquet"
        return load_data(fetch(_check(chosen["url"])), name), name
    raise ValueError(f"Unknown source: {source}")
