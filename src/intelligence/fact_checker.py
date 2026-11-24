"""
External Fact-Check Verification Module
Uses NewsAPI for cross-referencing and Google Fact Check API for claim validation.
Provides a verification_score (0.0 - 1.0) that feeds into the credibility pipeline.
"""

import os
import requests
import xml.etree.ElementTree as ET
from urllib.parse import quote
from dotenv import load_dotenv

load_dotenv()

# ─── API Configuration ─────────────────────────────────────────────
# NewsAPI has been disabled as requested to avoid rate limits and errors
NEWSAPI_KEY = None
GOOGLE_FACTCHECK_KEY = os.getenv("GOOGLE_FACTCHECK_KEY")

GOOGLE_FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


def _extract_search_keywords(title: str, max_words: int = 6) -> str:
    """
    Extracts the most meaningful keywords from a title for API search.
    Strips common filler words to improve search precision.
    """
    if not title:
        return ""
    
    stop_words = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 'to',
        'for', 'of', 'with', 'by', 'from', 'and', 'or', 'but', 'not', 'has',
        'have', 'had', 'be', 'been', 'being', 'do', 'does', 'did', 'will',
        'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that',
        'these', 'those', 'it', 'its', 'as', 'also', 'than', 'after', 'before',
        'says', 'said', 'over', 'up', 'out', 'into', 'about', 'how', 'what',
        'when', 'where', 'who', 'which', 'why', 'new', 'all', 'more', 'most'
    }
    
    words = title.split()
    # Keep words that are meaningful (not stop words, not too short)
    keywords = [w.strip('.,!?:;"\'-()[]') for w in words 
                if w.lower().strip('.,!?:;"\'-()[]') not in stop_words and len(w) > 2]
    
    return " ".join(keywords[:max_words])


# ── Known fact-checking outlets and debunk signal terms ───────────────────────
_DEBUNK_TERMS = [
    "fact check", "fact-check", "fake alert", "hoax", "debunk", "false claim",
    "misleading", "not true", "myth", "busted", "fake news", "untrue", "fabricated",
    "no, ", "won't", "wont", "did not", "was not declared", "claim is false",
    "scam", "fraud", "false", "rumour", "rumor"
]

_FACTCHECK_DOMAINS = [
    "snopes", "politifact", "factcheck", "factly", "boomlive", "boom live",
    "alt news", "altnews", "vishvas news", "quint fit", "thip media", "lead stories"
]


def cross_reference_news(title: str, api_key: str = None) -> dict:
    """
    Cross-references a headline against Google News RSS to verify authenticity:
      1. Detects if professional fact-checkers have already flagged it as a HOAX / FAKE.
      2. If not a hoax, measures how widely corroborated it is across reputable news outlets.
    Free, no API key needed, no rate limits.
    """
    if not title or len(title.strip()) < 10:
        return {"score": 0.5, "total_results": 0, "matching_sources": [], "debunk_count": 0, "status": "skipped"}

    try:
        keywords = _extract_search_keywords(title, max_words=6)
        if not keywords or len(keywords) < 5:
            return {"score": 0.5, "total_results": 0, "matching_sources": [], "debunk_count": 0, "status": "skipped"}

        encoded = quote(keywords)
        url = f"https://news.google.com/rss/search?q={encoded}&hl=en"

        resp = requests.get(url, headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }, timeout=8)

        if resp.status_code != 200:
            print(f"  [CrossRef] Google News RSS returned {resp.status_code}")
            return {"score": 0.5, "total_results": 0, "matching_sources": [], "debunk_count": 0, "status": "error"}

        root = ET.fromstring(resp.content)
        items = root.findall('.//item')
        total_results = len(items)

        sources = []
        debunk_titles = []
        debunk_count = 0

        for item in items[:15]:
            item_title_el = item.find('title')
            item_source_el = item.find('source')
            item_title = (item_title_el.text if item_title_el is not None else '').lower()
            item_source = (item_source_el.text if item_source_el is not None else '').lower()

            if item_source_el is not None and item_source_el.text:
                sources.append(item_source_el.text)

            is_debunk = (
                any(term in item_title for term in _DEBUNK_TERMS)
                or any(dom in item_source for dom in _FACTCHECK_DOMAINS)
            )
            if is_debunk:
                debunk_count += 1
                if item_title_el is not None and item_title_el.text:
                    debunk_titles.append(item_title_el.text)

        # ── Smart Scoring ─────────────────────────────────────────────────────
        # Case A: Debunk articles found -> This is an active hoax/fake news!
        if debunk_count >= 2:
            score = 0.10
        elif debunk_count == 1:
            score = 0.25
        # Case B: Zero outlets reporting -> completely unverified claim
        elif total_results == 0:
            score = 0.20
        # Case C: Widely corroborated by legitimate reporting
        elif total_results >= 15:
            score = 0.90
        elif total_results >= 8:
            score = 0.80
        elif total_results >= 4:
            score = 0.65
        else:
            score = 0.45

        print(f"  [CrossRef] Google News RSS: {total_results} results, {debunk_count} debunks -> score={score}")
        return {
            "score": round(score, 4),
            "total_results": total_results,
            "debunk_count": debunk_count,
            "debunk_titles": debunk_titles[:3],
            "matching_sources": list(dict.fromkeys(sources))[:5],
            "status": "ok"
        }

    except requests.exceptions.Timeout:
        print("  [CrossRef] Google News RSS timeout")
        return {"score": 0.5, "total_results": 0, "matching_sources": [], "debunk_count": 0, "status": "error"}
    except Exception as e:
        print(f"  [CrossRef] Google News RSS error: {e}")
        return {"score": 0.5, "total_results": 0, "matching_sources": [], "debunk_count": 0, "status": "error"}


def check_fact_claim(title: str, api_key: str = None) -> dict:
    """
    Queries Google Fact Check Tools API to see if professional fact-checkers
    have reviewed a claim matching this headline.
    
    Returns:
        {
            "score": float (0.0 - 1.0),
            "claims_found": int,
            "ratings": list[str],       # e.g. ["False", "Mostly True"]
            "fact_check_urls": list[str],
            "status": "ok" | "error" | "skipped"
        }
    """
    key = api_key or GOOGLE_FACTCHECK_KEY
    if not key:
        return {"score": 0.5, "claims_found": 0, "ratings": [], "fact_check_urls": [], "status": "skipped"}
    
    query = _extract_search_keywords(title, max_words=8)
    if not query or len(query) < 5:
        return {"score": 0.5, "claims_found": 0, "ratings": [], "fact_check_urls": [], "status": "skipped"}
    
    try:
        response = requests.get(GOOGLE_FACTCHECK_URL, params={
            "query": query,
            "key": key,
            "languageCode": "en"
        }, timeout=5)
        
        if response.status_code != 200:
            print(f"  [FactCheck] Google API error: {response.status_code}")
            return {"score": 0.5, "claims_found": 0, "ratings": [], "fact_check_urls": [], "status": "error"}
        
        data = response.json()
        claims = data.get("claims", [])
        
        if not claims:
            # No fact-check found — neutral score (we don't penalize for absence)
            return {"score": 0.5, "claims_found": 0, "ratings": [], "fact_check_urls": [], "status": "ok"}
        
        # Parse ratings from fact-checkers
        ratings = []
        urls = []
        for claim in claims[:5]:
            for review in claim.get("claimReview", []):
                rating_text = review.get("textualRating", "").lower()
                ratings.append(review.get("textualRating", "Unknown"))
                urls.append(review.get("url", ""))
        
        # Convert textual ratings to a numeric score
        # Positive ratings boost, negative ratings penalize
        positive_terms = ['true', 'correct', 'accurate', 'mostly true', 'partly true']
        negative_terms = ['false', 'fake', 'misleading', 'incorrect', 'pants on fire', 
                         'mostly false', 'partly false', 'fabricated', 'hoax', 'scam']
        
        positive_count = sum(1 for r in ratings if any(p in r.lower() for p in positive_terms))
        negative_count = sum(1 for r in ratings if any(n in r.lower() for n in negative_terms))
        total_rated = positive_count + negative_count
        
        if total_rated == 0:
            score = 0.5  # Neutral if ratings are ambiguous
        elif negative_count > positive_count:
            # More fact-checkers say it's false
            score = max(0.1, 0.5 - (negative_count / total_rated) * 0.4)
        else:
            # More fact-checkers say it's true
            score = min(1.0, 0.5 + (positive_count / total_rated) * 0.4)
        
        return {
            "score": round(score, 4),
            "claims_found": len(claims),
            "ratings": ratings[:3],
            "fact_check_urls": urls[:3],
            "status": "ok"
        }
    
    except requests.exceptions.Timeout:
        print("  [FactCheck] Google API timeout")
        return {"score": 0.5, "claims_found": 0, "ratings": [], "fact_check_urls": [], "status": "error"}
    except Exception as e:
        print(f"  [FactCheck] Google API exception: {e}")
        return {"score": 0.5, "claims_found": 0, "ratings": [], "fact_check_urls": [], "status": "error"}


def verify_article(title: str, newsapi_key: str = None, google_key: str = None) -> dict:
    """
    Orchestrator: Runs Google News RSS cross-referencing AND
    Google Fact Check claim validation.
    
    Returns:
        {
            "verification_score": float (0.0 - 1.0),
            "cross_reference": { score, total_results, matching_sources, status },
            "fact_check": { score, claims_found, ratings, ... },
        }
    """
    cross_ref = cross_reference_news(title)
    fact_check = check_fact_claim(title, api_key=google_key)
    
    # Combine scores from both sources
    if fact_check.get("status") == "ok" and fact_check.get("claims_found", 0) > 0:
        # Google Fact Check found relevant claims — weight it more heavily
        verification_score = fact_check["score"] * 0.6 + cross_ref["score"] * 0.4
    elif cross_ref.get("status") == "ok":
        # No fact-check claims found, rely on cross-reference coverage
        verification_score = cross_ref["score"]
    else:
        verification_score = 0.5  # Both failed — neutral fallback
    
    return {
        "verification_score": round(verification_score, 4),
        "cross_reference": cross_ref,
        "fact_check": fact_check
    }


# ─── Quick Test ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  FACT CHECKER — Testing")
    print("=" * 60)
    
    test_headlines = [
        "Three held for running illegal e-cigarette racket, vapes worth 34 lakh seized",
        "UNESCO declares Indian National Anthem the best in the world",
        "India and Bangladesh sign new water-sharing agreement for Teesta river",
    ]
    
    for title in test_headlines:
        print(f"\n--- {title[:60]}... ---")
        result = verify_article(title)
        print(f"  Verification Score: {result['verification_score']}")
        print(f"  NewsAPI: {result['cross_reference']['total_results']} results, score={result['cross_reference']['score']}")
        print(f"  Google:  {result['fact_check']['claims_found']} claims, score={result['fact_check']['score']}")
