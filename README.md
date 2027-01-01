# SupportLens | Explainable ticket triage

**A local ML application that turns an incoming customer-support message into advisory queue and urgency recommendations.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

## Problem

Support tickets are often incomplete and ambiguous. Rather than immediately auto-routing them, SupportLens proposes a queue and an urgency level, exposes the model scores and useful text features, and flags uncertain predictions for a human to review.

This is an AI-assisted educational portfolio prototype using generated synthetic examples only, not a production service or a deployed support system.

## Quick start

Requires Python 3.11 or later.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn supportlens.api:app --reload
```

Open **http://127.0.0.1:8000** for an interactive demo, or **http://127.0.0.1:8000/docs** for Swagger UI. The model trains on first use, without external APIs or credentials.

Try a ticket:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"My subscription renewed twice and I need a refund. Work can continue for now using a temporary workaround."}'
```

Or use Docker:

```bash
docker build -t supportlens .
docker run --rm -p 8000:8000 supportlens
```

## Design

```mermaid
flowchart LR
    A[Ticket text] --> B[Input validation]
    B --> C[TF-IDF words and bigrams]
    C --> D[Logistic regression: queue]
    C --> E[Logistic regression: priority]
    D --> F[Scores and positive feature signals]
    E --> F
    F --> G[Human review]
```

- **Routes:** Billing, Account Access, Technical, Product Guidance.
- **Urgency:** High, Medium, Low; modeled separately from the routing class.
- **Features:** TF-IDF unigrams and bigrams, sublinear term frequency, minimum document frequency of 2.
- **Models:** separate multinomial logistic regression classifiers.
- **Review flag:** top score below 0.65 or fewer than two known features; advisory only, not calibrated.
- **Model interpretation:** positive feature contributions are TF-IDF value × the predicted class's learned coefficient. They are not causal explanations.
- **Privacy scope:** no database, external inference call, or ticket persistence.

## Data and evaluation

The generator creates 648 synthetic tickets from 24 scenario groups, with separately varied impact language, context, greetings and closing phrases. Labels are balanced across routes and priorities.

The held-out evaluation deliberately reserves a complete route scenario per class and one urgency phrase per class. TF-IDF vocabulary and classifier weights are learned **only from training rows**.

| Split | Tickets | Scenario groups |
| --- | ---: | ---: |
| Training | 540 | 20 |
| Held out | 108 | 4 |

Measured on the deterministic held-out split:

| Task | Accuracy | Macro-F1 | Uniform chance accuracy |
| --- | ---: | ---: | ---: |
| Routing | 43.52% | 0.398 | 25% |
| Priority | 49.07% | 0.394 | 33.33% |

These modest results demonstrate limited generalization to unseen wording. The model is not reliable enough for autonomous routing. The test set is synthetic, small and template-based, and contains no real customer tickets. Future work would collect consented and anonymized examples, create an entirely new untouched holdout, compare with a keyword baseline and calibrate the scores using validation data.

The full per-class confusion matrices are available at `GET /metrics` or in `evaluation.json`. Reproduce them:

```bash
python -c "import json; from supportlens.model import TriageModel; print(json.dumps(TriageModel.train().metrics, indent=2))"
```

## API

| Method | Endpoint | Result |
| --- | --- | --- |
| GET | / | Interactive ticket analyzer |
| GET | /health | Service status |
| GET | /metrics | Held-out evaluation and matrices |
| POST | /predict | Routing, urgency, scores, feature signals, manual-review indicators |

`POST /predict` accepts JSON `{"text":"..."}` with 8–3000 characters. Invalid input returns HTTP 422.

## Test

```bash
python -m unittest discover -s tests -v
```

The suite verifies 8 behaviors: route and urgency class coverage, disjoint scenarios/exact texts, health endpoint, dashboard response, metrics counts, sample predictions, unknown-vocabulary review, and rejection of invalid input.

## Files

```
supportlens/data.py     synthetic dataset & grouped split
supportlens/model.py    classifiers, evaluation & explanations
supportlens/api.py      FastAPI endpoints
supportlens/index.html  responsive browser dashboard
tests/                 data & API checks
evaluation.json         reproducible synthetic holdout results
```

## Interview discussion

- Why a group split instead of random rows? Random rows would share many scenario templates, making evaluation overly optimistic.
- Why TF-IDF + logistic regression? The model is fast, inspectable and a sensible baseline before adding embeddings.
- What would improve reliability? Diverse consented data, a representative independent test set, uncertainty calibration and a human feedback loop.

Built as an AI-assisted portfolio learning project. No real customer data, production usage, or independently measured business impact is claimed.
