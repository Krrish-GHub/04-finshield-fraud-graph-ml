"""Tests for FinShield Fraud & Mule-Ring Detector."""

import unittest

from ml_engine import (
    SAMPLE_GRAPH_EDGES,
    SAMPLE_SEED_RISKS,
    FraudLogisticModel,
    propagate_graph_risk,
)


class TestFinShield(unittest.TestCase):
    def test_fraud_vs_legit_scoring(self) -> None:
        model = FraudLogisticModel()
        legit = model.score({"amount": 28, "velocity_1h": 1, "geo_mismatch": False, "new_device": False, "graph_ring_risk": 0.05})
        fraud = model.score({"amount": 3200, "velocity_1h": 8, "geo_mismatch": True, "new_device": True, "night_tx": True, "graph_ring_risk": 0.8})
        self.assertEqual(legit["decision"], "APPROVE")
        self.assertEqual(fraud["decision"], "BLOCK")

    def test_graph_propagation_elevates_shared_device_accounts(self) -> None:
        risks = propagate_graph_risk(SAMPLE_GRAPH_EDGES, SAMPLE_SEED_RISKS)
        self.assertGreater(risks["acct_102"], risks["acct_201"])
        self.assertGreater(risks["dev_X9"], 0.4)


if __name__ == "__main__":
    unittest.main()
