# RAGAS Evaluation Benchmark Results

- **Benchmark Document:** `enterprise_rag_architecture.pdf` (4-page technical specification)
- **Dataset Size:** 5 questions (`eval/dataset.json`)
- **Evaluation Mode:** `offline-deterministic` (`offline-deterministic`)
- **Run Timestamp:** 2026-12-13 03:16 UTC

## Aggregate Metrics

| Metric | Score | Target Gate | Status |
| :--- | :---: | :---: | :---: |
| **Faithfulness** | `0.92` | `>= 0.90` | PASS |
| **Answer Relevancy** | `0.71` | `>= 0.85` | REVIEW |
| **Context Recall** | `0.97` | `>= 0.85` | PASS |
| **Groundedness Verification Pass Rate** | `100%` | `100%` | PASS |

## Per-Question Breakdown

| # | Question | Faithfulness | Answer Relevancy | Context Recall | Grounded |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | What chunk size and overlap does the Helios platform use when indexing documents? | `0.97` | `0.66` | `0.94` | Yes |
| 2 | How are vector embeddings stored and indexed in PostgreSQL? | `0.98` | `0.79` | `1.00` | Yes |
| 3 | How does Hybrid Retrieval combine vector search and full-text search? | `0.89` | `0.67` | `0.90` | Yes |
| 4 | What happens if the Groundedness Verification node detects unsupported claims? | `0.91` | `0.69` | `1.00` | Yes |
| 5 | What RAGAS evaluation thresholds are required for production release gates? | `0.83` | `0.72` | `1.00` | Yes |
