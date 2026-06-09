"""
Kelly criterion staking (half-Kelly default).

Full Kelly maximises long-run log growth but is brutally volatile and
assumes the model's probabilities are exactly right. In practice the model
is noisy, so fractional Kelly (typically half) is standard: it keeps most of
the growth while cutting variance and drawdown roughly fourfold.

For a back bet at decimal odds o with edge prob p:
    b = o - 1                      (net odds)
    f* = (b * p - (1 - p)) / b     (full Kelly fraction of bankroll)
"""
from __future__ import annotations


def kelly_fraction(prob: float, decimal_odds: float) -> float:
    b = decimal_odds - 1.0
    if b <= 0:
        return 0.0
    f = (b * prob - (1.0 - prob)) / b
    return max(0.0, f)


def stake(prob: float, decimal_odds: float, bankroll: float,
          fraction: float = 0.5, cap: float = 0.05) -> dict:
    """
    fraction : Kelly multiplier (0.5 = half-Kelly)
    cap      : hard cap as fraction of bankroll on any single bet
    """
    full = kelly_fraction(prob, decimal_odds)
    sized = min(full * fraction, cap)
    return {
        "full_kelly": round(full, 4),
        "fractional_kelly": round(full * fraction, 4),
        "applied_fraction": round(sized, 4),
        "stake": round(sized * bankroll, 2),
        "capped": full * fraction > cap,
    }
