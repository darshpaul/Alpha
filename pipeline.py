import os
import json
import time
import hashlib
import datetime as dt
from pathlib import Path
from typing import Literal

import httpx
import feedparser
import numpy as np
from pydantic import BaseModel
from google import genai
from google.genai import types, errors

DATA_DIR = Path(".")
EDITIONS_PATH = DATA_DIR / "editions.json"
FEEDBACK_PATH = DATA_DIR / "feedback.json"
TASTE_PATH = DATA_DIR / "taste_profile.txt"
SEEN_PATH = DATA_DIR / "seen_ids.json"

TRIAGE_MODEL = os.getenv("TRIAGE_MODEL", "gemini-3.5-flash-lite")
WRITER_MODEL = os.getenv("WRITER_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

client = genai.Client()

def generate_with_retry(model: str, contents, config=None, fallback_model: str | None = None):
    models = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])
    last_err = None
    for m in models:
        for attempt, delay in enumerate((0, 4, 10, 20), start=1):
            if delay:
                time.sleep(delay)
            try:
                kwargs = {"model": m, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                return client.models.generate_content(**kwargs)
            except (errors.ServerError, errors.APIError) as e:
                last_err = e
                code = getattr(e, "code", None)
                if code not in (429, 500, 502, 503, 504):
                    raise
                print(f"[warn] {m} returned {code} on attempt {attempt}; retrying...")
        print(f"[warn] {m} exhausted retries; trying fallback if available...")
    raise last_err

class TriageScore(BaseModel):
    id: str
    falsifiable_mechanism: int   # 1-5
    contrarian_value: int        # 1-5
    tangible_consequence: int    # 1-5
    anti_hype: int               # 1-5 (5 = zero hype, 1 = benchmark slop)
    cross_domain_bonus: bool
    reject: bool
    reason: str

class TriageBatch(BaseModel):
    scores: list[TriageScore]

class EditorialArticle(BaseModel):
    headline: str                # 5-9 words, stark, no clickbait
    domain: Literal["AI", "Econ", "Finance", "Politics"]
    motif: str                   # 2-3 words for Art Institute of Chicago engraving/painting
    brief: list[str]             # Exactly 2 tight paragraphs
    expanded: list[str]          # Exactly 5 dense analytical paragraphs

def fetch_hf_daily_papers(limit: int = 25) -> list[dict]:
    url = "https://huggingface.co/api/daily_papers"
    r = httpx.get(url, timeout=20)
    r.raise_for_status()
    items = []
    for entry in r.json()[:limit]:
        p = entry.get("paper", {})
        upvotes = p.get("upvotes", 0)
        if upvotes < 8:
            continue
        pid = p.get("id", "")
        items.append({
            "id": f"hf:{pid}",
            "title": p.get("title", "").strip(),
            "abstract": p.get("summary", "").strip(),
            "authors": ", ".join(a.get("name", "") for a in p.get("authors", [])[:3]),
            "source": f"arXiv / HF ({upvotes}↑)",
            "domain_hint": "AI",
            "url": f"https://arxiv.org/abs/{pid}",
            "has_artifact": bool(entry.get("githubRepo") or p.get("githubRepo")),
            "signal_boost": min(upvotes / 50.0, 1.0),
        })
    return items

def fetch_arxiv(query: str, domain_hint: str, max_results: int = 20) -> list[dict]:
    url = (
        f"http://export.arxiv.org/api/query?search_query={query}"
        f"&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    )
    feed = feedparser.parse(url)
    items = []
    for e in feed.entries:
        abstract = " ".join(e.summary.split())
        has_code = any(k in abstract.lower() for k in ["github.com", "huggingface.co", "code is available", "dataset"])
        items.append({
            "id": f"arxiv:{e.id.split('/abs/')[-1]}",
            "title": " ".join(e.title.split()),
            "abstract": abstract,
            "authors": ", ".join(a.name for a in e.authors[:3]),
            "source": f"arXiv {e.arxiv_primary_category['term']}" if "arxiv_primary_category" in e else "arXiv",
            "domain_hint": domain_hint,
            "url": e.link,
            "has_artifact": has_code,
            "signal_boost": 0.4 if has_code else 0.0,
        })
    return items

def fetch_rss(url: str, source_name: str, domain_hint: str, limit: int = 15) -> list[dict]:
    feed = feedparser.parse(url)
    items = []
    for e in feed.entries[:limit]:
        link = e.get("link", "")
        uid = hashlib.md5(link.encode()).hexdigest()[:10]
        items.append({
            "id": f"{source_name.lower()}:{uid}",
            "title": " ".join(e.get("title", "").split()),
            "abstract": " ".join(e.get("summary", "").split())[:2000],
            "authors": e.get("author", source_name),
            "source": source_name,
            "domain_hint": domain_hint,
            "url": link,
            "has_artifact": False,
            "signal_boost": 0.3,
        })
    return items

def gather_candidates(slot: Literal["10AM", "8PM"]) -> list[dict]:
    candidates = []
    if slot == "10AM":
        candidates += fetch_hf_daily_papers(25)
        candidates += fetch_arxiv("cat:q-fin.TR+OR+cat:q-fin.MF+OR+cat:q-fin.PM+OR+cat:q-fin.EC", "Finance", 20)
        candidates += fetch_rss("https://www.bis.org/doclist/wppubls.rss", "BIS", "Finance", 10)
        candidates += fetch_rss("https://www.federalregister.gov/api/v1/documents.rss?conditions%5Btype%5D%5B%5D=RULE", "Federal Register", "Politics", 10)
    else:
        candidates += fetch_rss("https://www.nber.org/rss/new.xml", "NBER", "Econ", 20)
        candidates += fetch_arxiv("cat:econ.GN+OR+cat:econ.TH", "Econ", 15)
        candidates += fetch_rss("https://philpapers.org/rss/social-and-political-philosophy.xml", "PhilPapers", "Politics", 15)
        candidates += fetch_hf_daily_papers(15)

    seen = set(json.loads(SEEN_PATH.read_text())) if SEEN_PATH.exists() else set()
    unique = {}
    for c in candidates:
        if c["id"] not in seen and c["title"] and len(c["abstract"]) > 120:
            unique[c["id"]] = c
    return list(unique.values())

def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    res = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    return [e.values for e in res.embeddings]

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0

def load_feedback() -> list[dict]:
    if not FEEDBACK_PATH.exists():
        return []
    return json.loads(FEEDBACK_PATH.read_text())

def score_taste(candidates: list[dict], feedback: list[dict]) -> dict[str, float]:
    if not feedback:
        return {c["id"]: 0.0 for c in candidates}

    missing_idx = [i for i, f in enumerate(feedback) if "embedding" not in f]
    if missing_idx:
        vecs = embed_texts([f"{feedback[i]['headline']}. {feedback[i].get('summary', '')}" for i in missing_idx])
        for idx, vec in zip(missing_idx, vecs):
            feedback[idx]["embedding"] = vec
        FEEDBACK_PATH.write_text(json.dumps(feedback))

    liked_vecs = [np.array(f["embedding"]) for f in feedback if f["vote"] == 1]
    disliked_vecs = [np.array(f["embedding"]) for f in feedback if f["vote"] == -1]

    cand_vecs = embed_texts([f"{c['title']}. {c['abstract'][:600]}" for c in candidates])
    scores = {}
    for c, vec in zip(candidates, cand_vecs):
        v = np.array(vec)
        pos = np.mean(sorted([cosine_sim(v, lv) for lv in liked_vecs], reverse=True)[:3]) if liked_vecs else 0.0
        neg = np.mean(sorted([cosine_sim(v, dv) for dv in disliked_vecs], reverse=True)[:3]) if disliked_vecs else 0.0
        scores[c["id"]] = float(pos - 1.25 * neg)
    return scores

def maybe_refresh_taste_constitution(feedback: list[dict]) -> str:
    if len(feedback) < 6:
        return TASTE_PATH.read_text() if TASTE_PATH.exists() else ""
    if TASTE_PATH.exists() and len(feedback) % 15 != 0:
        return TASTE_PATH.read_text()

    likes = [f"- {f['headline']} ({f['domain']})" for f in feedback if f["vote"] == 1][-20:]
    dislikes = [f"- {f['headline']} ({f['domain']})" for f in feedback if f["vote"] == -1][-20:]
    prompt = f"""Distill the reader's intellectual taste into 6 razor-sharp bullet rules (3 'Seek', 3 'Reject') for filtering frontier research.
LIKED:\n{chr(10).join(likes)}
DISLIKED:\n{chr(10).join(dislikes)}"""
    res = generate_with_retry(model=TRIAGE_MODEL, contents=prompt)
    TASTE_PATH.write_text(res.text.strip())
    return res.text.strip()

def triage_candidates(candidates: list[dict], taste_rules: str) -> dict[str, TriageScore]:
    payload = [
        {"id": c["id"], "domain": c["domain_hint"], "source": c["source"],
         "has_code": c["has_artifact"], "title": c["title"], "abstract": c["abstract"][:900]}
        for c in candidates
    ]
    prompt = f"""You are a ruthless frontier-research editor hunting for TANGIBLE ALPHA across AI, Economics, Finance, and Politics/Political Philosophy.
Score every paper 1-5 on:
1. falsifiable_mechanism: Concrete causal mechanism, mathematical edge, or structural constraint?
2. contrarian_value: Breaks consensus or exposes a blind spot?
3. tangible_consequence: Changes how someone builds, invests, or models the world in 6-24 months?
4. anti_hype: 5 = rigorous & novel; 1 = incremental 0.3% benchmark tweak, survey, or p-hacked backtest.
Set cross_domain_bonus=true if it sits at the intersection of 2+ domains.
Set reject=true if anti_hype <= 2 or tangible_consequence <= 2.

READER TASTE CONSTITUTION:
{taste_rules or "No custom profile yet. Prioritize high-mechanism, low-hype breakthroughs."}

CANDIDATES:
{json.dumps(payload)}"""

    res = generate_with_retry(
        model=TRIAGE_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TriageBatch,
            temperature=0.2,
        ),
    )
    batch = TriageBatch.model_validate_json(res.text)
    return {s.id: s for s in batch.scores}

def synthesize_article(paper: dict) -> dict:
    prompt = f"""Rewrite this research paper into a stark, deadpan, ultra-dense intelligence brief (yews.news cadence: zero hype, zero filler, concrete numbers and mechanisms).
- headline: 5-9 words, declarative, no colons or clickbait.
- brief: Exactly 2 tight paragraphs (thesis + mechanism/alpha).
- expanded: Exactly 5 dense paragraphs (1: thesis, 2: methodology/data, 3: core quantitative findings, 4: second-order implications, 5: what it breaks or enables).
- motif: 2-3 words for a classical monochrome painting/engraving pairing (e.g., "roman marble bust", "shipwreck etching", "gold coins still life").

PAPER:
Title: {paper['title']}
Authors: {paper['authors']}
Source: {paper['source']}
Abstract: {paper['abstract']}"""

    res = generate_with_retry(
        model=WRITER_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EditorialArticle,
            temperature=0.3,
        ),
        fallback_model=FALLBACK_MODEL,
    )
    time.sleep(1.5)
    art = EditorialArticle.model_validate_json(res.text)
    return {
        "id": paper["id"],
        "headline": art.headline,
        "domain": art.domain,
        "source": paper["source"],
        "authors": paper["authors"],
        "url": paper["url"],
        "motif": art.motif,
        "brief": art.brief,
        "expanded": art.expanded,
    }

def run_edition(slot: Literal["10AM", "8PM"]):
    candidates = gather_candidates(slot)
    if not candidates:
        print("No new candidates found.")
        return

    feedback = load_feedback()
    taste_scores = score_taste(candidates, feedback)
    taste_rules = maybe_refresh_taste_constitution(feedback)
    triage_map = triage_candidates(candidates, taste_rules)

    ranked = []
    for c in candidates:
        t = triage_map.get(c["id"])
        if not t or t.reject:
            continue
        alpha = (
            t.falsifiable_mechanism * 0.30
            + t.contrarian_value * 0.25
            + t.tangible_consequence * 0.30
            + t.anti_hype * 0.15
            + (0.5 if t.cross_domain_bonus else 0.0)
            + c["signal_boost"] * 0.4
        )
        combined = alpha + (taste_scores.get(c["id"], 0.0) * 1.5)
        ranked.append((combined, alpha, c))

    ranked.sort(key=lambda x: x[0], reverse=True)
    winners = [x[2] for x in ranked[:7]]
    winner_ids = {w["id"] for w in winners}

    wildcards = sorted([x for x in ranked if x[2]["id"] not in winner_ids], key=lambda x: x[1], reverse=True)
    if wildcards:
        winners.append(wildcards[0][2])

    articles = [synthesize_article(p) for p in winners]

    pst = dt.timezone(dt.timedelta(hours=-8))
    today_label = dt.datetime.now(pst).strftime("%m %d %y")
    data = json.loads(EDITIONS_PATH.read_text()) if EDITIONS_PATH.exists() else {"editions": {}}
    data["editions"].setdefault(today_label, {"10AM": [], "8PM": []})
    data["editions"][today_label][slot] = articles
    EDITIONS_PATH.write_text(json.dumps(data, indent=2))

    seen = set(json.loads(SEEN_PATH.read_text())) if SEEN_PATH.exists() else set()
    seen.update(a["id"] for a in articles)
    SEEN_PATH.write_text(json.dumps(sorted(seen)))
    print(f"Published {len(articles)} articles for {today_label} {slot}.")

if __name__ == "__main__":
    force = os.getenv("FORCE_SLOT", "").strip()
    if force in ("10AM", "8PM"):
        slot = force
    else:
        pst = dt.timezone(dt.timedelta(hours=-8))
        slot = "10AM" if dt.datetime.now(pst).hour < 15 else "8PM"
    run_edition(slot)
