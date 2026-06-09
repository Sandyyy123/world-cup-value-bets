"""
Dixon-Coles bivariate Poisson model for football match prediction.

Standard independent Poisson underweights the dependence between the two
teams' scores in low-scoring games (0-0, 1-0, 0-1, 1-1). Dixon & Coles (1997)
introduce a correction term tau(x, y; lambda, mu, rho) that re-weights exactly
those four scorelines, plus a time-decay weighting so recent matches count more.

Reference: Dixon, M.J. and Coles, S.G. (1997), "Modelling Association Football
Scores and Inefficiencies in the Football Betting Market", JRSS-C 46(2): 265-280.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson


def _tau(x, y, lam, mu, rho):
    """Low-score dependence correction. Vectorised over x, y arrays."""
    x = np.asarray(x)
    y = np.asarray(y)
    out = np.ones_like(x, dtype=float)
    out = np.where((x == 0) & (y == 0), 1.0 - lam * mu * rho, out)
    out = np.where((x == 0) & (y == 1), 1.0 + lam * rho, out)
    out = np.where((x == 1) & (y == 0), 1.0 + mu * rho, out)
    out = np.where((x == 1) & (y == 1), 1.0 - rho, out)
    return out


class DixonColes:
    """
    Fit attack/defence strengths, home advantage, and the rho correction
    by maximum likelihood with exponential time decay.
    """

    def __init__(self, xi: float = 0.0):
        # xi = time-decay rate per day. 0.0 disables decay.
        self.xi = xi
        self.teams: list[str] = []
        self.params: dict | None = None

    def _neg_log_likelihood(self, p, idx_h, idx_a, gh, ga, weights, n):
        attack = p[:n]
        defence = p[n:2 * n]
        home_adv = p[2 * n]
        rho = p[2 * n + 1]
        lam = np.exp(home_adv + attack[idx_h] + defence[idx_a])
        mu = np.exp(attack[idx_a] + defence[idx_h])
        tau = _tau(gh, ga, lam, mu, rho)
        # guard against log of non-positive tau during optimisation
        tau = np.clip(tau, 1e-10, None)
        ll = (np.log(tau)
              + poisson.logpmf(gh, lam)
              + poisson.logpmf(ga, mu))
        return -np.sum(weights * ll)

    def fit(self, home, away, home_goals, away_goals, match_days=None):
        """
        home, away          : iterables of team names
        home_goals, away_goals : iterables of ints
        match_days          : optional iterable of "days before now" for decay
        """
        home = list(home)
        away = list(away)
        gh = np.asarray(home_goals, dtype=float)
        ga = np.asarray(away_goals, dtype=float)
        self.teams = sorted(set(home) | set(away))
        index = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        idx_h = np.array([index[t] for t in home])
        idx_a = np.array([index[t] for t in away])

        if match_days is None or self.xi == 0.0:
            weights = np.ones(len(gh))
        else:
            weights = np.exp(-self.xi * np.asarray(match_days, dtype=float))

        # init: attack=0, defence=0, home_adv=0.25, rho=-0.1
        p0 = np.concatenate([np.zeros(n), np.zeros(n), [0.25, -0.1]])
        # sum-to-zero constraint on attack keeps the model identifiable
        cons = ({"type": "eq", "fun": lambda p: np.sum(p[:n])},)
        # rho must stay small so the tau correction keeps every low-score
        # probability positive; attack/defence/home_adv are left free.
        bounds = [(None, None)] * (2 * n) + [(None, None), (-0.2, 0.2)]
        res = minimize(
            self._neg_log_likelihood, p0,
            args=(idx_h, idx_a, gh, ga, weights, n),
            constraints=cons, bounds=bounds, method="SLSQP",
            options={"maxiter": 300, "ftol": 1e-7},
        )
        self.params = {
            "attack": dict(zip(self.teams, res.x[:n])),
            "defence": dict(zip(self.teams, res.x[n:2 * n])),
            "home_adv": float(res.x[2 * n]),
            "rho": float(res.x[2 * n + 1]),
            "converged": bool(res.success),
        }
        return self

    def score_matrix(self, home_team: str, away_team: str, max_goals: int = 10):
        """Full scoreline probability matrix P[i, j] = P(home i, away j)."""
        if self.params is None:
            raise RuntimeError("call fit() first")
        a, d = self.params["attack"], self.params["defence"]
        lam = np.exp(self.params["home_adv"] + a[home_team] + d[away_team])
        mu = np.exp(a[away_team] + d[home_team])
        ph = poisson.pmf(np.arange(max_goals + 1), lam)
        pa = poisson.pmf(np.arange(max_goals + 1), mu)
        mat = np.outer(ph, pa)
        # apply DC correction to the 2x2 low-score block
        for i in (0, 1):
            for j in (0, 1):
                mat[i, j] *= _tau(i, j, lam, mu, self.params["rho"])
        return mat / mat.sum()

    def match_probabilities(self, home_team: str, away_team: str):
        """Return (home_win, draw, away_win) 1X2 probabilities."""
        m = self.score_matrix(home_team, away_team)
        home_win = float(np.tril(m, -1).sum())   # home goals > away goals
        draw = float(np.trace(m))
        away_win = float(np.triu(m, 1).sum())
        return {"home": home_win, "draw": draw, "away": away_win}
