"""
Odds handling: de-vigging and expected value.

Bookmaker odds embed a margin ("vig"/"overround"): the implied probabilities
sum to >1. To compare a model against a fair market price we must strip the
margin first. Two methods are provided:

  - proportional (multiplicative): simplest, divides each implied prob by the
    overround. Biases toward favourites.
  - shin: Shin (1993) accounts for insider trading and is closer to true
    probabilities, especially on longshots.

Expected value of a back bet at decimal odds o with true prob p is:
    EV = p * (o - 1) - (1 - p)
A positive EV bet is one where model prob exceeds the de-vigged market prob.
"""
from __future__ import annotations

import numpy as np


def implied_probs(decimal_odds):
    return 1.0 / np.asarray(decimal_odds, dtype=float)


def devig_proportional(decimal_odds):
    imp = implied_probs(decimal_odds)
    return imp / imp.sum()


def devig_shin(decimal_odds, max_iter: int = 100, tol: float = 1e-10):
    """Shin (1993) de-vigging. Solves for the insider-trade proportion z."""
    pi = implied_probs(decimal_odds)
    pi = pi / pi.sum()  # normalise to handle the overround scale
    z = 0.0
    for _ in range(max_iter):
        sqrt_term = np.sqrt(z ** 2 + 4 * (1 - z) * pi ** 2)
        p = (sqrt_term - z) / (2 * (1 - z))
        p = p / p.sum()
        new_z = np.clip(np.sum(p) - 1.0 + 0.0, -0.2, 0.2)  # damped update
        # recompute z from the standard Shin fixed point
        new_z = max(0.0, (np.sum(sqrt_term) - 2) / (np.sum(pi) - 1 + 1e-12)) if abs(np.sum(pi) - 1) > 1e-9 else 0.0
        if abs(new_z - z) < tol:
            break
        z = new_z
    return p


def expected_value(model_prob: float, decimal_odds: float) -> float:
    """EV per 1 unit staked."""
    return model_prob * (decimal_odds - 1.0) - (1.0 - model_prob)


def best_odds_across_books(book_odds: dict[str, dict[str, float]]):
    """
    book_odds: {bookmaker: {"home": o, "draw": o, "away": o}, ...}
    Returns the best (max) decimal odds available per outcome across books.
    This is the line-shopping step: always bet into the best price.
    """
    outcomes = ("home", "draw", "away")
    best = {}
    for o in outcomes:
        prices = [(b, v[o]) for b, v in book_odds.items() if o in v]
        if prices:
            book, price = max(prices, key=lambda kv: kv[1])
            best[o] = {"odds": price, "book": book}
    return best


def find_value_bets(model_probs: dict, book_odds: dict, devig="shin",
                    min_ev: float = 0.0):
    """
    Compare model probabilities to de-vigged consensus and flag +EV bets.
    Uses best available price for the EV calc, consensus de-vig for fair prob.
    """
    outcomes = ("home", "draw", "away")
    # consensus de-vig: average implied across books then de-vig
    consensus = {o: [] for o in outcomes}
    for b, v in book_odds.items():
        for o in outcomes:
            if o in v:
                consensus[o].append(v[o])
    avg_odds = [np.mean(consensus[o]) for o in outcomes]
    fair = devig_shin(avg_odds) if devig == "shin" else devig_proportional(avg_odds)
    fair_probs = dict(zip(outcomes, fair))

    best = best_odds_across_books(book_odds)
    bets = []
    for o in outcomes:
        if o not in best:
            continue
        price = best[o]["odds"]
        ev = expected_value(model_probs[o], price)
        if ev > min_ev:
            bets.append({
                "outcome": o,
                "model_prob": round(model_probs[o], 4),
                "fair_market_prob": round(fair_probs[o], 4),
                "best_odds": price,
                "book": best[o]["book"],
                "ev": round(ev, 4),
                "edge": round(model_probs[o] - fair_probs[o], 4),
            })
    return bets
