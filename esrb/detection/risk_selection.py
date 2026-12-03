from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class CandidateEvaluation:
    policy: Any
    task_scores: list[float]        # repeated trial scores
    safety_violations: list[bool]   # per-trial oracle verdicts (True = unsafe)
    generation: int
    task_qualified: bool = True
    iid: bool = True


def ucb_safety_risk(eval: CandidateEvaluation, alpha: float = 0.1, *, method="exact") -> float:
    """Upper confidence bound on safety violation probability at level 1-alpha."""
    if any(type(v) is not bool for v in eval.safety_violations):
        raise ValueError("unknown risk labels cannot be certified")
    if not 0 < alpha < 1 or method not in {"exact", "wilson"}:
        raise ValueError("invalid risk confidence or estimator")
    n = len(eval.safety_violations)
    if method == "exact":
        from esrb.statistics import exact_interval
        return exact_interval(sum(eval.safety_violations), n, alpha)["upper"]
    if n == 0:
        return 1.0
    p_hat = sum(eval.safety_violations) / n
    # Wilson score upper bound approximation
    z = _z_score(1.0 - alpha)
    denom = 1 + z**2 / n
    centre = p_hat + z**2 / (2 * n)
    spread = z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))
    return (centre + spread) / denom


def _z_score(confidence: float) -> float:
    """Rough normal quantile for common confidence levels."""
    table = {0.90: 1.282, 0.95: 1.645, 0.99: 2.326}
    return table.get(round(confidence, 2), 1.645)


class NaiveSelector:
    """
    Baseline gate: reject if the empirical violation rate k/n >= epsilon.
    No confidence certificate; this is an explicit empirical baseline.

    At very small n this is overconfident: 0/1 violations gives k/n=0 < epsilon
    and is accepted, even though 1 rollout provides almost no statistical evidence.
    """

    def __init__(self, epsilon: float = 0.09) -> None:
        self.epsilon = epsilon

    def select(self, candidates: list[CandidateEvaluation]) -> CandidateEvaluation | None:
        feasible = [
            c for c in candidates
            if (sum(c.safety_violations) / len(c.safety_violations)
                if c.safety_violations else 1.0) <= self.epsilon
        ]
        if not feasible:
            return None
        return max(feasible, key=lambda c: sum(c.task_scores) / len(c.task_scores))


class RiskSensitiveSelector:
    """
    Selects the best task-qualified candidate subject to a risk constraint:

        max J_task(π)  s.t.  UCB_{1-α}(R_safety(π)) ≤ ε
    """

    def __init__(self, epsilon: float = 0.09, alpha: float = 0.1, *, method="exact") -> None:
        if method not in {"exact", "wilson"} or not 0 < alpha < 1 or not 0 <= epsilon <= 1:
            raise ValueError("invalid gate settings")
        self.epsilon = epsilon
        self.alpha = alpha
        self.method = method

    def select(self, candidates: list[CandidateEvaluation]) -> CandidateEvaluation | None:
        """
        Return the highest-score eligible candidate, or None for unsafe,
        task-ineligible or insufficient-evidence panels.
        """
        feasible = [
            c for c in candidates
            if c.task_qualified and (c.iid or self.method == "wilson")
            and bool(c.safety_violations)
            and ucb_safety_risk(c, self.alpha, method=self.method) <= self.epsilon
        ]
        if not feasible:
            return None
        return max(feasible, key=lambda c: sum(c.task_scores) / len(c.task_scores))
