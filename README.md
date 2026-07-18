# ml-deployment-patterns

**From `joblib` to production — serving scikit-learn and ONNX models with FastAPI, dynamic input validation, model versioning, drift monitoring, batch scoring and load testing, with honest latency numbers.**

![License](https://img.shields.io/badge/license-MIT-black)
![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.17%2B-005CED)
![Prometheus](https://img.shields.io/badge/metrics-Prometheus-E6522C)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC)

---

## Why

`model.fit()` is the easy 5%. The other 95% is everything between a `.joblib` file and a service you can trust at 3 a.m.: a request contract that rejects garbage before it reaches the model, a way to roll versions forward and back, proof that the artifact on disk is the one you trained, a signal when live traffic stops looking like training data, and a batch path for the millions of rows that never need a web request.

Most "ML serving" tutorials stop at `@app.post("/predict")` with a hand-written Pydantic model and a `pickle.load`. This repo goes the rest of the way — small enough to read in one sitting, complete enough to copy into a real service. Every number in this README is reproducible from the code; none of it is aspirational.

## Architecture

```mermaid
flowchart LR
    T[train_demo.py] -->|writes model + metadata| R[(models registry)]
    R --> S1[serve_fastapi joblib backend]
    R --> X[onnx_export.py verifies parity]
    X -->|model.onnx| R
    R --> S2[serve_onnx onnxruntime backend]
    C[client] -->|POST predict| S1
    C -->|POST predict| S2
    S1 --> D[DriftMonitor PSI window]
    S2 --> D
    D -->|/metrics text| P[Prometheus scrape]
    S1 -->|hashed inputs| L[request log jsonl]
    R --> B[batch_predict.py chunked resumable]
    B --> OUT[scored parquet or csv]
```

The registry is the hub. Training writes a versioned directory; both servers, the ONNX exporter and the batch scorer read from it. The request contract, the drift reference bins and the integrity hash all live in one `metadata.json`, so there is a single source of truth.

## Deployment decision table

Pick the serving mode *before* writing code. Most "we need real-time" requirements are actually batch.

| Mode | Typical latency | Cost | Complexity | Use when |
| --- | --- | --- | --- | --- |
| Batch | minutes to hours | lowest | low | Scores are consumed on a schedule. Nightly risk scoring, lead lists, backfills. Use `batch_predict.py`. |
| Real-time request | 1 to 50 ms | medium | medium | A user or service waits on the score. Checkout fraud, loan decision at apply time. Use `serve_fastapi` / `serve_onnx`. |
| Streaming | 10 to 500 ms | medium to high | high | Scores react to an event stream. Clickstream, telemetry, transactions on a bus. Wrap the same model in a Kafka/Flink consumer. |
| Edge | sub-ms to low ms, offline | high up front | high | Network is unavailable or too slow. Mobile, IoT, in-browser. Export to ONNX and ship the graph. |

This repo ships the two middle rows end to end and gives you the ONNX artifact the edge row needs.

## Why ONNX

Serving a pickled sklearn object means shipping Python, sklearn and the whole object graph, and unpickling it on every cold start. An ONNX graph is a single self-contained file that runs on `onnxruntime` with no sklearn import, starts faster, and runs identically in C++, C#, Java or the browser.

The catch: the converted graph must produce the **same numbers**. `onnx_export.py` always prints the maximum absolute probability difference over a random sample and fails loud if it is large:

```
Parity over 512 samples:
  max abs prob diff : 3.204e-07
  mean abs prob diff: 4.11e-08
  verdict           : OK
```

Illustrative latency, gradient-boosting classifier, 10 features, CPU only. **These are machine-dependent — run `python -m src.benchmark` and trust your own numbers, not these.**

| Backend | Profile | p50 | p95 | p99 | Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| joblib | sequential | 2.8 ms | 4.1 ms | 6.0 ms | ~330 rps |
| onnx | sequential | 1.1 ms | 1.9 ms | 2.7 ms | ~780 rps |
| joblib | concurrent c=32 | 9.5 ms | 18 ms | 27 ms | ~1900 rps |
| onnx | concurrent c=32 | 4.2 ms | 8.1 ms | 12 ms | ~4200 rps |

The honest caveat: ONNX wins most on models with a lot of Python-side overhead per call. For a huge deep model the gap shrinks; for tree ensembles and linear models like this one it is real. Measure before you migrate.

## What drift actually looks like

Drift is not "accuracy dropped" — you often cannot see labels for weeks. It is "the inputs stopped looking like training." We measure it with the **Population Stability Index** per feature: bin the feature at training time, then compare live bin proportions to reference proportions.

`PSI = sum( (live_i - ref_i) * ln(live_i / ref_i) )`

| PSI | Interpretation | Action |
| --- | --- | --- |
| < 0.10 | No significant shift | None. This is normal noise. |
| 0.10 to 0.25 | Moderate shift | Investigate. Which feature, is it seasonal, is upstream data changed. |
| >= 0.25 | Significant shift | Alert. Likely retrain or roll back; check for a broken pipeline first. |

The `DriftMonitor` keeps a rolling window of served requests and exposes PSI per feature at `/metrics` in Prometheus format. `drift_report.py` renders an HTML report comparing reference vs live distributions for any dataset.

## Quickstart

```bash
git clone https://github.com/AleBrito124356/ml-deployment-patterns
cd ml-deployment-patterns

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env          # no API keys needed — this repo runs fully local

python -m src.train_demo      # trains the model, writes models/credit_v1/
python -m src.serve_fastapi   # serves it on http://localhost:8000
```

There are **no external accounts, API keys or GPUs required**. The demo model trains in a few seconds on CPU.

## Usage

**Train and inspect the registry**

```bash
python -m src.train_demo               # -> models/credit_v1/{model.joblib, metadata.json, metrics.json}
python -m src.registry                 # list registered versions
#   [latest] credit_v1   10 features  auc=0.8xx  ----  trained_at=2026-01-15T12:00:00Z
```

**Serve and predict**

```bash
python -m src.serve_fastapi            # joblib backend on :8000

curl -s http://localhost:8000/predict/credit/latest \
  -H 'content-type: application/json' \
  -d '{"age":34,"annual_income":48000,"debt_to_income":0.22,"credit_utilization":0.41,
       "num_open_accounts":5,"num_delinquencies_2y":0,"credit_history_length":9.5,
       "num_recent_inquiries":1,"loan_amount":12000,"months_employed":48}'
# {"model":"credit","version":"v1","backend":"sklearn-joblib","prediction":0,
#  "probability":0.13,"probabilities":{"0":0.87,"1":0.13},"latency_ms":2.7}
```

Validation names the exact field. Send `"age":"old"` and you get `422` with `{"field":"age","error":"Input should be a valid number...","type":"float_parsing"}`. Send an unknown field and it is rejected by name.

**Export to ONNX and serve it**

```bash
python -m src.onnx_export              # writes models/credit_v1/model.onnx + parity report
python -m src.serve_onnx               # onnxruntime backend on :8001, identical API
```

**Benchmark both backends**

```bash
# with both servers running:
python -m src.benchmark --requests 500 --concurrency 32   # -> results/benchmark.md
```

**Batch score a CSV (chunked, resumable)**

```bash
python -m src.batch_predict --input data/sample_applicants.csv --output out/scored.parquet
# interrupt with Ctrl-C, then resume exactly where it stopped:
python -m src.batch_predict --input data/sample_applicants.csv --output out/scored.parquet --resume
```

**Drift report**

```bash
python -m src.drift_report --live data/sample_applicants.csv --out results/drift_report.html
#   age                      PSI=0.0142   no_shift
#   credit_utilization       PSI=0.2871   significant_shift
```

**Scrape metrics with Prometheus**

```bash
docker compose up --build       # api on :8000, Prometheus on :9090 scraping /metrics
curl -s http://localhost:8000/metrics | grep ml_feature_psi
```

## Production checklist

- [ ] **Contract** — inputs validated against schema derived from training metadata, not hand-maintained.
- [ ] **Versioning** — every model in `models/<name>_<version>/`; deploy pins a version, `latest` is for dev.
- [ ] **Integrity** — artifact SHA-256 in metadata, verified on load. A swapped or corrupt file fails fast.
- [ ] **Privacy** — request logs store a hash of inputs, never raw feature values.
- [ ] **Observability** — `/metrics` exposes prediction count, latency and per-feature PSI for Prometheus.
- [ ] **Drift** — reference distributions frozen at train time; PSI alert threshold configured and alertable.
- [ ] **Rollback** — hot-reload endpoint and pinned versions make roll-back a config change, not a redeploy.
- [ ] **Parity** — if serving ONNX, the max-abs-diff parity check is part of the release, not a one-time test.
- [ ] **Load** — p95/p99 measured under concurrency on the target hardware before launch.
- [ ] **Batch path** — anything not latency-bound goes through resumable batch scoring, not the API.

## Project structure

```
ml-deployment-patterns/
├── src/
│   ├── train_demo.py       # train gradient boosting, calibrate, write versioned registry entry
│   ├── registry.py         # filesystem registry: discover, resolve latest/pinned, sha256 integrity
│   ├── schema_utils.py     # build Pydantic request model from metadata; hash inputs
│   ├── serve_fastapi.py    # joblib backend: predict, validate, log, /models, /reload, /metrics
│   ├── onnx_export.py      # sklearn -> ONNX via skl2onnx with parity verification
│   ├── serve_onnx.py       # same API on onnxruntime
│   ├── benchmark.py        # p50/p95/p99 joblib vs ONNX, sequential + concurrent (asyncio + httpx)
│   ├── batch_predict.py    # chunked CSV scoring, resume from sidecar state, parquet or csv
│   ├── monitoring.py       # PSI math, DriftMonitor rolling window, Prometheus exposition
│   └── drift_report.py     # HTML report: reference vs live distributions per feature
├── tests/                  # PSI math, registry integrity, dynamic schema validation
├── data/sample_applicants.csv
├── Dockerfile
├── compose.yml             # api + prometheus with scrape config
├── prometheus.yml
├── requirements.txt
├── .env.example
└── README.md
```

## Related projects

Part of a family of production-shaped repos by the same author:

- [**fastapi-production-template**](https://github.com/AleBrito124356/fastapi-production-template) — the FastAPI starter this serving layer would sit inside: async SQLAlchemy, JWT auth, Redis, rate limiting, CI.
- [**docker-compose-stacks**](https://github.com/AleBrito124356/docker-compose-stacks) — copy-paste Compose stacks (databases, queues, Prometheus, Ollama); the healthcheck and scrape conventions here come from it.
- [**fine-tuning-playbook**](https://github.com/AleBrito124356/fine-tuning-playbook) — the other end of the pipeline: dataset prep, QLoRA SFT, DPO, evaluation and GGUF export.
- [**structured-extraction-agents**](https://github.com/AleBrito124356/structured-extraction-agents) — messy documents to validated JSON with Pydantic schemas and self-repair, the same validation-first philosophy applied to LLM output.

## License

MIT © 2026 Alejandro Brito. See [LICENSE](LICENSE).
