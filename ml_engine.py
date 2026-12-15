"""FinShield Payment Fraud & Mule-Ring Graph ML Engine.

Combines:
1. L2-regularized Logistic Regression trained via SGD on payment behavioral features.
2. Iterative Graph Risk Propagation across shared device/account/merchant edges
   to surface coordinated money-mule rings.
3. Per-feature log-odds attribution (explainable AI for fraud analysts).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Dict, List, Tuple


FEATURES = [
    "amount_norm",       # log(amount) / 10
    "velocity_1h",       # tx count in last hour / 10
    "geo_mismatch",      # 1.0 if IP country != card country
    "new_device",        # 1.0 if unseen device fingerprint
    "night_tx",          # 1.0 if 00:00 - 05:00 local time
    "graph_ring_risk",   # propagated neighbor risk [0, 1]
]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


class FraudLogisticModel:
    """SGD-trained Logistic Regression with log-odds feature attribution."""

    def __init__(self) -> None:
        self.weights: List[float] = [0.0] * len(FEATURES)
        self.bias: float = -2.2
        self._train_synthetic()

    def _train_synthetic(self) -> None:
        rng = random.Random(101)
        dataset: List[Tuple[List[float], int]] = []
        for _ in range(400):
            is_fraud = 1 if rng.random() < 0.35 else 0
            if is_fraud:
                x = [
                    rng.uniform(0.55, 1.0),
                    rng.uniform(0.4, 1.0),
                    1.0 if rng.random() < 0.75 else 0.0,
                    1.0 if rng.random() < 0.8 else 0.0,
                    1.0 if rng.random() < 0.6 else 0.0,
                    rng.uniform(0.35, 1.0),
                ]
            else:
                x = [
                    rng.uniform(0.1, 0.55),
                    rng.uniform(0.05, 0.35),
                    1.0 if rng.random() < 0.08 else 0.0,
                    1.0 if rng.random() < 0.12 else 0.0,
                    1.0 if rng.random() < 0.1 else 0.0,
                    rng.uniform(0.0, 0.25),
                ]
            dataset.append((x, is_fraud))

        lr = 0.25
        l2 = 0.005
        for _ in range(35):
            rng.shuffle(dataset)
            for x, y in dataset:
                pred = _sigmoid(sum(w * xi for w, xi in zip(self.weights, x)) + self.bias)
                err = pred - y
                for i in range(len(self.weights)):
                    self.weights[i] -= lr * (err * x[i] + l2 * self.weights[i])
                self.bias -= lr * err

    def score(self, tx: Dict[str, object]) -> Dict[str, object]:
        amount = max(float(tx.get("amount", 50.0)), 1.0)
        vec = [
            min(math.log1p(amount) / 10.0, 1.0),
            min(float(tx.get("velocity_1h", 1)) / 10.0, 1.0),
            1.0 if tx.get("geo_mismatch") else 0.0,
            1.0 if tx.get("new_device") else 0.0,
            1.0 if tx.get("night_tx") else 0.0,
            min(max(float(tx.get("graph_ring_risk", 0.0)), 0.0), 1.0),
        ]
        contribs = {
            name: round(w * xi, 4) for name, w, xi in zip(FEATURES, self.weights, vec)
        }
        logit = sum(contribs.values()) + self.bias
        prob = _sigmoid(logit)
        decision = "BLOCK" if prob >= 0.72 else "REVIEW" if prob >= 0.42 else "APPROVE"
        return {
            "fraud_probability": round(prob, 4),
            "decision": decision,
            "feature_contributions": contribs,
        }


def propagate_graph_risk(
    edges: List[Tuple[str, str]], seed_risks: Dict[str, float], iterations: int = 4, decay: float = 0.65
) -> Dict[str, float]:
    """Propagate fraud risk across an account/device graph (PageRank-style)."""
    adj: Dict[str, List[str]] = defaultdict(list)
    nodes = set(seed_risks.keys())
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
        nodes.add(u)
        nodes.add(v)

    risk = {n: seed_risks.get(n, 0.05) for n in nodes}
    for _ in range(iterations):
        next_risk = {}
        for n in nodes:
            nbrs = adj.get(n, [])
            nbr_max = max((risk[nb] for nb in nbrs), default=0.0)
            nbr_avg = sum(risk[nb] for nb in nbrs) / len(nbrs) if nbrs else 0.0
            propagated = decay * (0.6 * nbr_max + 0.4 * nbr_avg)
            next_risk[n] = round(min(1.0, max(seed_risks.get(n, 0.05), propagated)), 4)
        risk = next_risk
    return risk


SAMPLE_GRAPH_EDGES = [
    ("acct_101", "dev_X9"),
    ("acct_102", "dev_X9"),
    ("acct_103", "dev_X9"),
    ("acct_103", "merch_fastcash"),
    ("acct_201", "dev_home1"),
    ("acct_202", "dev_home2"),
]
SAMPLE_SEED_RISKS = {
    "acct_101": 0.92,
    "acct_102": 0.15,
    "acct_103": 0.20,
    "acct_201": 0.04,
    "acct_202": 0.05,
}
