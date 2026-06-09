"""
Daily value-bet pipeline entry point.

Runs end-to-end in demo mode with no keys:
    python main.py

In production (macOS / Mac Mini), schedule with `schedule` or launchd/cron:
    fetch fixtures + odds -> run Dixon-Coles -> de-vig + EV -> Polymarket signal
    -> half-Kelly stakes -> Claude interpretation -> Telegram notification.
"""
from __future__ import annotations

import os

from dixon_coles import DixonColes
from odds import find_value_bets
from kelly import stake
from clients import (get_odds, parse_book_odds, get_polymarket_price,
                     confirmation_signal, interpret_with_claude)


def train_demo_model() -> DixonColes:
    """Tiny illustrative training set. Replace with martj42 international CSV."""
    # home, away, hg, ag
    games = [
        ("Brazil", "Serbia", 2, 0), ("Brazil", "Switzerland", 1, 0),
        ("France", "Australia", 4, 1), ("France", "Denmark", 2, 1),
        ("Argentina", "Mexico", 2, 0), ("Argentina", "Poland", 2, 0),
        ("Switzerland", "Serbia", 3, 2), ("Denmark", "Australia", 0, 1),
        ("Mexico", "Poland", 0, 0), ("Serbia", "Switzerland", 2, 3),
        ("Brazil", "Argentina", 1, 1), ("France", "Brazil", 1, 2),
    ]
    m = DixonColes(xi=0.0)
    m.fit([g[0] for g in games], [g[1] for g in games],
          [g[2] for g in games], [g[3] for g in games])
    return m


def run(bankroll: float = 1000.0, demo: bool = True):
    model = train_demo_model()
    events = get_odds(demo=demo)
    lines = []
    for ev in events:
        home, away = ev["home_team"], ev["away_team"]
        if home not in model.teams or away not in model.teams:
            continue
        probs = model.match_probabilities(home, away)
        book_odds = parse_book_odds(ev)
        bets = find_value_bets(probs, book_odds, devig="shin", min_ev=0.0)
        pm = get_polymarket_price(f"{home}-vs-{away}", demo=demo)
        signal = confirmation_signal(probs, pm)
        for b in bets:
            sz = stake(b["model_prob"], b["best_odds"], bankroll, fraction=0.5)
            note = interpret_with_claude(b, probs, signal, demo=demo)
            lines.append({
                "match": f"{home} vs {away}", "signal": signal,
                "stake": sz["stake"], **b, "note": note,
            })
    return lines


def format_telegram(lines) -> str:
    if not lines:
        return "No value bets found today."
    out = ["*Value bets today*\n"]
    for l in lines:
        out.append(
            f"*{l['match']}* - back {l['outcome'].upper()} @ {l['best_odds']} "
            f"({l['book']})\nEV {l['ev']:+.2f} | edge {l['edge']:+.1%} | "
            f"stake {l['stake']} | Polymarket: {l['signal']}\n_{l['note']}_\n"
        )
    return "\n".join(out)


if __name__ == "__main__":
    results = run(bankroll=float(os.getenv("BANKROLL", "1000")), demo=True)
    print(format_telegram(results))
