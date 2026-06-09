"""
Walk-forward backtesting and calibration.

Why walk-forward, not k-fold: matches are time-ordered. K-fold cross-validation
leaks future information into the training set (you would train on the 2022 final
to predict a 2018 group game), which inflates the apparent edge. Walk-forward
only ever trains on matches that occurred before the one being predicted, exactly
mirroring how the model runs in production.

Metrics:
  - calibration: do bets the model rates 60% actually win ~60% of the time?
    Measured with reliability bins and Brier score.
  - CLV (closing line value): did we bet at better odds than the closing price?
    Positive CLV is the single most reliable predictor of long-term profit,
    because the closing line is the sharpest estimate of true probability.
  - ROI vs benchmark: profit per unit staked against a naive "bet every favourite".
"""
from __future__ import annotations

import numpy as np


def walk_forward_splits(match_dates, min_train: int = 100):
    """
    Yield (train_idx, test_idx) where every test match is strictly after all
    train matches. Expands the training window one match at a time.
    """
    order = np.argsort(match_dates)
    for k in range(min_train, len(order)):
        yield order[:k], order[k:k + 1]


def brier_score(probs, outcomes):
    """Multiclass Brier for 1X2. probs: (n,3), outcomes: index 0/1/2."""
    probs = np.asarray(probs)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(outcomes)), outcomes] = 1
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def reliability_bins(pred_prob, won, n_bins: int = 10):
    """Calibration table: predicted vs observed win rate per probability bin."""
    pred_prob = np.asarray(pred_prob)
    won = np.asarray(won, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (pred_prob >= bins[i]) & (pred_prob < bins[i + 1])
        if m.sum() == 0:
            continue
        rows.append({
            "bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}",
            "n": int(m.sum()),
            "predicted": round(float(pred_prob[m].mean()), 3),
            "observed": round(float(won[m].mean()), 3),
        })
    return rows


def clv(bet_odds, closing_odds):
    """
    Closing line value as a percentage. Positive means we beat the close.
    CLV% = (bet_odds / closing_odds - 1) * 100, using de-vigged probabilities
    is more rigorous, but the raw-odds version is the common quick proxy.
    """
    bet_odds = np.asarray(bet_odds, dtype=float)
    closing_odds = np.asarray(closing_odds, dtype=float)
    return (bet_odds / closing_odds - 1.0) * 100.0


def roi(stakes, returns):
    """Return on investment over a sequence of settled bets."""
    stakes = np.asarray(stakes, dtype=float)
    returns = np.asarray(returns, dtype=float)
    total = stakes.sum()
    return float((returns.sum() - total) / total * 100.0) if total else 0.0
