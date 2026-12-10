# RAG Eval Workbench

A backend-first **benchmarking and regression-testing harness for RAG pipelines** in Python—compare chunking and retrieval strategies side by side using `Recall@K`, `MRR`, and latency metrics, built in small daily engineering increments.

## Planned Increments (Issues / PRs)
- [x] **Increment 1:** Project structure, deterministic text chunker, unit tests, and GitHub Actions CI
- [ ] **Increment 2:** FastAPI service skeleton (`/health`, `/documents/chunk`) + Pydantic schemas + API tests
- [ ] **Increment 3:** In-memory / BM25 keyword retriever + evaluation dataset loader
- [ ] **Increment 4:** Vector embeddings + PostgreSQL/`pgvector` hybrid RRF retrieval
- [ ] **Increment 5:** Automated retrieval evaluation metrics (`Recall@K`, `MRR`, latency tracking)
- [ ] **Increment 6:** `Dockerfile` + `docker-compose.yml` + React/Next.js inspection UI

## Quick Start

```bash
# Run unit tests
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
