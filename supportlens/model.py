"""CPU-only, explainable text baseline with transparent held-out evaluation."""
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from .data import Ticket, make_tickets, split_tickets

def build_classifier():
    return Pipeline([
        ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=500, random_state=42)),
    ])

@dataclass
class TriageModel:
    route: Pipeline
    priority: Pipeline
    metrics: dict

    @classmethod
    def train(cls):
        train, test = split_tickets(make_tickets())
        train_text = [r.text for r in train]
        test_text = [r.text for r in test]
        route, priority = build_classifier(), build_classifier()
        results = {"train_samples": len(train), "test_samples": len(test),
                   "train_groups": len({r.scenario_id for r in train}),
                   "test_groups": len({r.scenario_id for r in test}),
                   "split": "Held-out scenario families and one distinct impact phrase per class"}
        for name, model in (("route", route), ("priority", priority)):
            model.fit(train_text, [getattr(r, name) for r in train])
            expected = [getattr(r, name) for r in test]
            predicted = model.predict(test_text)
            labels = list(model.classes_)
            results[name] = {"accuracy": float(accuracy_score(expected, predicted)),
                             "macro_f1": float(f1_score(expected, predicted, average="macro")),
                             "labels": labels,
                             "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist()}
        return cls(route, priority, results)

    @staticmethod
    def _explain(pipeline, text):
        probabilities = pipeline.predict_proba([text])[0]
        best = int(probabilities.argmax())
        labels = list(pipeline.classes_)
        vectorizer = pipeline.named_steps["vectorizer"]
        features = vectorizer.get_feature_names_out()
        row = vectorizer.transform([text]).tocoo()
        coefficients = pipeline.named_steps["classifier"].coef_[best]
        weighted = [(str(features[i]), float(value * coefficients[i])) for i, value in zip(row.col, row.data)]
        signals = [term for term, weight in sorted(weighted, key=lambda item: item[1], reverse=True) if weight > 0][:5]
        score = float(probabilities[best])
        return {
            "label": str(labels[best]),
            "confidence": round(score, 4),
            "scores": {str(label): round(float(p), 4) for label, p in zip(labels, probabilities)},
            "positive_signals": signals,
            "needs_review": bool(score < 0.65 or row.nnz < 2),
        }

    def predict(self, text):
        return {"route": self._explain(self.route, text),
                "priority": self._explain(self.priority, text),
                "advisory": "Synthetic-data prototype: a human should review every recommendation."}
