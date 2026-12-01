
import unittest
import json
import hashlib
import math

from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError


BASE_URL = "http://127.0.0.1:8081"

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "artifacts"
    / "structural_causal_model.pkl"
)

TIMEOUT = 300


def api(path, method="GET", body=None):

    data = (
        json.dumps(body).encode("utf-8")
        if body is not None
        else None
    )

    request = Request(
        BASE_URL + path,
        data=data,
        method=method,
        headers={
            "Content-Type": "application/json"
        }
    )

    with urlopen(request, timeout=TIMEOUT) as response:
        return json.loads(response.read().decode())


def model_hash():

    return hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()


class TestCausalTwin(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.original_hash = model_hash()

        api("/api/models/rollback", "POST")

    @classmethod
    def tearDownClass(cls):

        api("/api/models/rollback", "POST")

        if model_hash() != cls.original_hash:

            raise RuntimeError(
                "Original structural model was modified."
            )

    def assertRisk(self, value):

        self.assertTrue(math.isfinite(value))
        self.assertGreaterEqual(value, 0)
        self.assertLessEqual(value, 100)

    def test_01_backend_health(self):

        result = api("/api/health")

        self.assertEqual(
            result["status"], "healthy"
        )

        self.assertTrue(
            result["model_loaded"]
        )

        self.assertEqual(
            result["learned_mechanisms"], 7
        )

    def test_02_standard_simulation(self):

        result = api(
            "/api/simulate",
            "POST",
            {
                "target_risk": 40,
                "safety_margin": 10,
                "actions": [
                    {
                        "variable": "request_rate",
                        "percent": -25
                    }
                ]
            }
        )

        uncertainty = result["uncertainty"]

        baseline = uncertainty[
            "baseline_mean_risk_pct"
        ]

        predicted = uncertainty[
            "intervention_mean_risk_pct"
        ]

        self.assertRisk(baseline)
        self.assertRisk(predicted)

        self.assertLess(predicted, baseline)

        self.assertAlmostEqual(
            baseline - predicted,
            uncertainty["mean_risk_reduction_pp"],
            places=5
        )

        self.assertTrue(
            uncertainty["conservative_target_met"]
        )

    def test_03_scientific_validation(self):

        result = api(
            "/api/validation/summary"
        )

        for key in [
            "advanced_validation",
            "baseline_comparison",
            "reliability",
            "mechanism_drift"
        ]:

            self.assertIn(key, result)

        self.assertEqual(
            result["advanced_validation"]
            ["incident_test_cases"],
            18
        )

    def test_04_reliability_benchmark(self):

        result = api(
            "/api/validation/reliability"
        )

        metrics = result["metrics"]

        original = metrics["original_policy"]

        guarded = metrics["guarded_policy"]

        self.assertEqual(
            original["false_safe_count"], 2
        )

        self.assertEqual(
            guarded["false_safe_count"], 0
        )

        self.assertEqual(
            guarded["correct_acceptances"], 18
        )

    def test_05_uncalibrated_action_protection(self):

        result = api(
            "/api/validation/guard",
            "POST",
            {
                "scenario":
                    "traffic_database_bottleneck",
                "variable": "request_rate",
                "percent": -25,
                "target_risk": 40
            }
        )

        self.assertFalse(result["accepted"])

        self.assertEqual(
            result["status"],
            "insufficient_evidence"
        )

    def test_06_mechanism_drift(self):

        result = api(
            "/api/validation/drift?seed=8101"
        )

        self.assertEqual(
            result["metrics"]
            ["drift_detection_rate_pct"],
            100.0
        )

        self.assertEqual(
            result["metrics"]
            ["stable_false_alarm_rate_pct"],
            0.0
        )

        self.assertTrue(
            result["evaluation"][0]
            ["mechanism_drift_detected"]
        )

    def test_07_model_registry(self):

        result = api("/api/models/status")

        self.assertEqual(
            result["ordinary_simulation_model"],
            "V0"
        )

        self.assertTrue(
            result[
                "v1_fingerprint_and_gate_verified"
            ]
        )

        self.assertFalse(
            result["production_activation"]
        )

    def test_08_model_switching_and_rollback(self):

        body = {
            "scenario":
                "traffic_database_bottleneck",
            "intervention":
                "traffic_minus_30"
        }

        try:

            api("/api/models/select/V0", "POST")

            original = api(
                "/api/models/simulate",
                "POST",
                body
            )

            self.assertEqual(
                original["model_version"], "V0"
            )

            selected = api(
                "/api/models/select/V1",
                "POST"
            )

            self.assertEqual(
                selected[
                    "selected_experimental_model"
                ],
                "V1"
            )

            candidate = api(
                "/api/models/simulate",
                "POST",
                body
            )

            self.assertEqual(
                candidate["model_version"], "V1"
            )

            self.assertEqual(
                original["seed"],
                candidate["seed"]
            )

            for result in [original, candidate]:

                self.assertRisk(
                    result["baseline_risk_pct"]
                )

                self.assertRisk(
                    result["predicted_risk_pct"]
                )

                self.assertAlmostEqual(
                    result["baseline_risk_pct"]
                    - result["predicted_risk_pct"],
                    result["risk_reduction_pp"],
                    places=5
                )

                self.assertFalse(
                    result[
                        "automatic_action_execution"
                    ]
                )

            self.assertNotEqual(
                original["predicted_risk_pct"],
                candidate["predicted_risk_pct"]
            )

            status = api("/api/models/status")

            self.assertEqual(
                status["ordinary_simulation_model"],
                "V0"
            )

            print("\n\nV0 VS V1 EXPERIMENTAL COMPARISON")

            for result in [original, candidate]:

                print(
                    f"{result['model_version']} | "
                    f"Baseline="
                    f"{result['baseline_risk_pct']:.2f}% | "
                    f"Predicted="
                    f"{result['predicted_risk_pct']:.2f}% | "
                    f"Support="
                    f"{result['training_support_passed']}"
                )

        finally:

            rollback = api(
                "/api/models/rollback",
                "POST"
            )

        self.assertEqual(
            rollback["selected_experimental_model"],
            "V0"
        )

        self.assertEqual(
            rollback["ordinary_simulation_model"],
            "V0"
        )

    def test_09_invalid_scenario(self):

        with self.assertRaises(HTTPError) as error:

            api(
                "/api/models/simulate",
                "POST",
                {
                    "scenario": "invalid_incident",
                    "intervention":
                        "traffic_minus_30"
                }
            )

        self.assertEqual(
            error.exception.code, 422
        )

    def test_10_invalid_model_version(self):

        with self.assertRaises(HTTPError) as error:

            api(
                "/api/models/select/V99",
                "POST"
            )

        self.assertEqual(
            error.exception.code, 422
        )

    def test_11_replay_service(self):

        result = api("/api/replay/status")

        self.assertIn(
            result["status"],
            ["not_started", "ready", "completed"]
        )

    def test_12_model_integrity(self):

        self.assertEqual(
            model_hash(),
            self.original_hash
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)

