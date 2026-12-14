# RAG Eval Workbench

A backend-first **benchmarking and regression-testing harness for RAG pipelines** in Python—compare chunking and retrieval strategies side by side using `Recall@K`, `MRR`, and latency metrics, built in small daily engineering increments.

## Planned Increments (Issues / PRs)
- [x] **Increment 1:** Project structure, deterministic text chunker, unit tests, and GitHub Actions CI
- [x] **Increment 2:** In-memory Okapi BM25 retriever + evaluation metrics (`Recall@K`, `MRR`, p95 latency)
- [ ] **Increment 3:** FastAPI service skeleton (`/health`, `/documents/chunk`, `/eval`) + Pydantic schemas + API tests
- [ ] **Increment 4:** Evaluation dataset loader + CLI benchmark runner for comparing retrieval configs
- [ ] **Increment 5:** Vector embeddings + PostgreSQL/`pgvector` hybrid RRF retrieval
- [ ] **Increment 6:** `Dockerfile` + `docker-compose.yml` + React/Next.js inspection UI

## Quick Start

```bash
# Run unit tests
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
