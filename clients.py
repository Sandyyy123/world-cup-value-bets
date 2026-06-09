"""
API clients: The Odds API, Polymarket Gamma, and the Claude interpretation layer.

Each client has a demo fallback so the repo runs end-to-end without keys.
In production, keys load from .env via python-dotenv.
"""
from __future__ import annotations

import os
import requests

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
POLYMARKET_GAMMA = "https://gamma-api.polymarket.com"


def _demo_odds():
    """Illustrative event in The Odds API response shape, 3 bookmakers."""
    def book(title, h, d, a):
        return {"title": title, "markets": [{"key": "h2h", "outcomes": [
            {"name": "Brazil", "price": h}, {"name": "Draw", "price": d},
            {"name": "Argentina", "price": a}]}]}
    return [{
        "home_team": "Brazil", "away_team": "Argentina",
        "bookmakers": [
            book("Pinnacle", 2.10, 3.40, 3.60),
            book("Bet365", 2.05, 3.30, 3.75),
            book("William Hill", 2.15, 3.25, 3.50),
        ],
    }]


def get_odds(sport_key: str = "soccer_fifa_world_cup", api_key: str | None = None,
             regions: str = "eu,uk,us", markets: str = "h2h", demo: bool = False):
    """
    Fetch h2h (1X2) odds across 10+ bookmakers from The Odds API.
    Returns a list of events with per-book prices.
    """
    api_key = api_key or os.getenv("ODDS_API_KEY")
    if demo or not api_key:
        return _demo_odds()
    url = f"{ODDS_API_BASE}/sports/{sport_key}/odds"
    r = requests.get(url, params={
        "apiKey": api_key, "regions": regions,
        "markets": markets, "oddsFormat": "decimal",
    }, timeout=30)
    r.raise_for_status()
    return r.json()


def parse_book_odds(event: dict) -> dict[str, dict[str, float]]:
    """Reshape an Odds API event into {bookmaker: {home/draw/away: odds}}."""
    home, away = event["home_team"], event["away_team"]
    out = {}
    for bk in event.get("bookmakers", []):
        for m in bk.get("markets", []):
            if m["key"] != "h2h":
                continue
            prices = {o["name"]: o["price"] for o in m["outcomes"]}
            out[bk["title"]] = {
                "home": prices.get(home),
                "away": prices.get(away),
                "draw": prices.get("Draw"),
            }
    return out


def get_polymarket_price(slug_or_query: str, demo: bool = False):
    """
    Fetch prediction-market price from Polymarket Gamma (public, no key).
    Returns implied probabilities used as an independent confirmation signal.
    """
    if demo:
        return {"home": 0.46, "draw": 0.27, "away": 0.27, "source": "demo"}
    r = requests.get(f"{POLYMARKET_GAMMA}/markets",
                     params={"slug": slug_or_query, "closed": "false"}, timeout=30)
    r.raise_for_status()
    data = r.json()
    if not data:
        return None
    market = data[0]
    # Gamma returns outcomePrices as strings parallel to outcomes
    import json as _json
    outcomes = _json.loads(market.get("outcomes", "[]"))
    prices = [float(p) for p in _json.loads(market.get("outcomePrices", "[]"))]
    return {"outcomes": outcomes, "prices": prices, "source": "polymarket"}


def confirmation_signal(model_probs: dict, market: dict | None) -> str:
    """
    Compare model favourite to Polymarket favourite.
    CONFIRM if they agree, CONTRADICT if Polymarket disagrees with the model.
    """
    if not market:
        return "NO_DATA"
    model_fav = max(model_probs, key=model_probs.get)
    if "home" in market:
        pm = {k: market[k] for k in ("home", "draw", "away") if k in market}
        pm_fav = max(pm, key=pm.get)
        return "CONFIRM" if pm_fav == model_fav else "CONTRADICT"
    return "NO_DATA"


def interpret_with_claude(bet: dict, model_probs: dict, signal: str,
                          api_key: str | None = None, demo: bool = False) -> str:
    """
    Send the model output + divergence data to the Claude API and return a
    natural-language read on the bet. Uses the latest Claude model.
    """
    api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    prompt = (
        f"You are a betting analyst. A Dixon-Coles model flagged this value bet:\n"
        f"Outcome: {bet['outcome']} at odds {bet['best_odds']} ({bet['book']})\n"
        f"Model probability: {bet['model_prob']}, fair market: {bet['fair_market_prob']}, "
        f"EV: {bet['ev']:+.3f}, edge: {bet['edge']:+.3f}\n"
        f"Polymarket signal: {signal}\n"
        f"Full 1X2: {model_probs}\n"
        f"In 2-3 sentences, explain whether this bet is worth taking and the main risk."
    )
    if demo or not api_key:
        return (f"Model edge of {bet['edge']:+.1%} on {bet['outcome']} with a "
                f"{signal} signal from Polymarket. Reasonable value, but a single "
                f"low-scoring upset is the main risk in World Cup group play.")
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text
