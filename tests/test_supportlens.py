import unittest
from fastapi.testclient import TestClient
from supportlens.api import app, get_model
from supportlens.data import make_tickets, split_tickets

class DataTests(unittest.TestCase):
    def test_no_scenario_overlap(self):
        train, test = split_tickets(make_tickets())
        self.assertTrue({x.scenario_id for x in train}.isdisjoint({x.scenario_id for x in test}))
        self.assertTrue({x.text for x in train}.isdisjoint({x.text for x in test}))
    def test_classes_present_in_both_splits(self):
        train, test = split_tickets(make_tickets())
        for field in ["route", "priority"]:
            self.assertEqual({getattr(x, field) for x in train}, {getattr(x, field) for x in test})

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        get_model()
    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
    def test_index(self):
        self.assertIn("SupportLens", self.client.get("/").text)
    def test_metrics(self):
        metrics = self.client.get("/metrics").json()
        self.assertEqual((metrics["train_groups"],metrics["test_groups"]), (20,4))
        self.assertEqual((metrics["train_samples"],metrics["test_samples"]), (540,108))
        for label in ["route","priority"]:
            self.assertGreaterEqual(metrics[label]["macro_f1"],0)
            self.assertLessEqual(metrics[label]["macro_f1"],1)
    def test_sample_predictions(self):
        text = "my subscription renewed twice and I need a refund. Work can continue for now using a temporary workaround."
        result = self.client.post("/predict",json={"text":text})
        self.assertEqual(result.status_code,200)
        body=result.json()
        self.assertEqual(body["route"]["label"],"Billing")
        self.assertEqual(body["priority"]["label"],"Medium")
        for name in ["route", "priority"]:
            self.assertAlmostEqual(sum(body[name]["scores"].values()),1,places=3)
            self.assertTrue(body[name]["positive_signals"])
    def test_unseen_vocabulary_review(self):
        result=self.client.post("/predict",json={"text":"zzzz qqqq xxyy pppp"}).json()
        self.assertTrue(result["route"]["needs_review"])
        self.assertTrue(result["priority"]["needs_review"])
    def test_invalid_input(self):
        for text in ["", "       ", "a"*3001]:
            self.assertEqual(self.client.post("/predict",json={"text":text}).status_code,422)

if __name__=="__main__":
    unittest.main()
