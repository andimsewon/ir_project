# Evaluation record

## Historical results

Provenance: copied from the repository README that preceded the portfolio refresh on 6 December 2026. These numbers were not regenerated during the documentation update. The current Git tree does not include raw result files.

| Split | Metric | BM25 | BM25 + reranker | Absolute difference |
| :--- | :--- | ---: | ---: | ---: |
| Validation | MAP | 0.1495 | 0.1372 | -0.0123 |
| Validation | P@10 | 0.2080 | 0.1940 | -0.0140 |
| Validation | nDCG@10 | 0.3078 | 0.3178 | +0.0100 |
| Test | MAP | 0.1754 | 0.1535 | -0.0219 |
| Test | P@10 | 0.2120 | 0.1990 | -0.0130 |
| Test | nDCG@10 | 0.3584 | 0.3405 | -0.0179 |

## Interpretation

A gain at the top of the validation ranking coexists with lower overall precision and MAP. Test metrics all fall in this reported comparison. Candidate coverage, model/domain mismatch, and tuning choices are plausible explanations to test, not established findings.

## Reproduce and preserve an experiment

1. Download the configured dataset and preserve the dataset/split identifiers.
2. Build the relevant indices and record model revisions and indexing settings.
3. Save dependency versions, Python version, hardware, and commit SHA.
4. Run validation first; select settings without using the test labels.
5. Save TREC run files, qrels identifiers, metric definitions, and candidate counts.
6. Evaluate once on test using the selected settings.
7. For comparisons, retain per-query scores and assess uncertainty before claiming improvement.

The existing entry point is [run_eval.py](../run_eval.py). Generated summaries belong under `results/`. Do not treat this historical table as a substitute for the run artifacts.
