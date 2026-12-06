<p><img src="./assets/portfolio-banner.svg" width="100%" alt="SAP · Search & Retrieval Workbench" /></p>

# SAP · Search & Retrieval Workbench

**Information retrieval · Lexical baselines, neural retrieval, and reranking**

An inspectable retrieval pipeline for studying where ranking methods help and where they fail. The project implements an inverted index and lexical rankers, adds pretrained sparse/dense retrievers, and exposes search and evaluation through Streamlit and CLI tools.

[한국어 설명](./README.ko.md) · [Evaluation notes](./docs/evaluation.md) · [Project report](./PROJECT_REPORT.md)

## Why this project

Retrieval quality depends on the corpus, candidate set, and evaluation metric. SAP makes these choices visible: BM25 and TF-IDF provide lexical baselines, SPLADE and dense embeddings add neural alternatives, and an optional cross-encoder reranks candidate documents.

| Layer | Implementation |
| :--- | :--- |
| Lexical retrieval | Custom inverted index, BM25, TF-IDF |
| Neural retrieval | SPLADE; dense embeddings with optional FAISS ANN |
| Refinement | Query expansion and cross-encoder reranking |
| Inspection | Streamlit UI, snippets, score explanations, CLI |
| Evaluation | TREC run export, MAP, P@k, Recall@k, nDCG |

## Architecture

```mermaid
flowchart TD
    Q["Query"] --> P["Tokenisation / optional expansion"]
    P --> L["BM25 / TF-IDF"]
    P --> S["SPLADE"]
    P --> D["Dense / FAISS"]
    L --> C["Candidate documents"]
    S --> C
    D --> C
    C --> R["Optional cross-encoder reranking"]
    R --> U["Search UI / CLI"]
    R --> E["TREC runs and evaluation"]
```

[Search orchestration](./src/searcher.py) keeps method selection separate from indexing and ranking. Lexical indexing/ranking is custom code; pretrained neural models and their frameworks are external dependencies.

## Try it in seconds

```bash
git clone https://github.com/andimsewon/ir_project.git
cd ir_project
python scripts/smoke_retrieval.py
```

This runs the actual index, BM25 ranker, and search orchestrator on three synthetic documents with no downloads or required third-party packages. It checks persistence, expected top hits, and empty/unseen queries. It is a runnable implementation check, not a relevance benchmark.

## Quick start: BM25

Start with the lightweight interface. It does not need neural model downloads.

```bash
git clone https://github.com/andimsewon/ir_project.git
cd ir_project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-bm25.txt
python -m pip install ir_datasets tqdm
python download_data.py
python build_index.py
streamlit run app_bm25.py
```

Windows activation: `.venv\Scripts\activate`. The data download needs network access and enough space for the corpus and generated index.

Already have a compatible local corpus? Place `data/documents.tsv` with header `doc_id<TAB>text`, then build the index. The index is created locally and is not bundled.

## Neural retrieval & full interface

```bash
python -m pip install -r requirements.txt
python build_splade_index.py --device cpu
python build_dense_index.py --device cpu
streamlit run app.py
```

Build the indices required by the method you intend to use. Optional ANN support requires `faiss-cpu`; DirectML support requires `torch-directml` and compatible hardware. Neural indexing can take substantially longer than the lexical path.

- SPLADE model: `naver/splade-cocondenser-ensembledistil`
- Dense model: `BAAI/bge-base-en-v1.5`
- Reranker: `BAAI/bge-reranker-base`

## Evaluation

The configured benchmark is `wikir/en1k`, downloaded through `ir_datasets`. Query and relevance files are stored under `data/`.

```bash
python run_eval.py --split validation
python run_eval.py --split test
python run_eval.py --split validation --method splade
python run_eval.py --split validation --method dense_ann
streamlit run app_eval.py
```

The evaluator saves run files and metric summaries under `results/`. Neural methods require their corresponding indices; standard evaluation requires `pytrec_eval`.

### A useful negative result

The earlier README recorded the following BM25/reranker comparison. These are **historically reported values**, not a new experiment; raw runs and an environment manifest are not committed in the current repository.

| Split | Metric | BM25 | BM25 + reranker |
| :--- | :--- | ---: | ---: |
| Validation | MAP | 0.1495 | 0.1372 |
| Validation | nDCG@10 | 0.3078 | 0.3178 |
| Test | MAP | 0.1754 | 0.1535 |
| Test | nDCG@10 | 0.3584 | 0.3405 |

The reported validation gain in nDCG@10 does not extend to test. This motivates investigating candidate recall, domain fit, and sensitivity to reranking settings. It does not establish a general advantage for the neural stage.

[Full reported table and reproduction checklist →](./docs/evaluation.md)

## Code map

| Start here | Purpose |
| :--- | :--- |
| [src/indexer.py](./src/indexer.py) | Posting lists, document statistics, index persistence |
| [src/ranker.py](./src/ranker.py) · [src/tfidf_ranker.py](./src/tfidf_ranker.py) | Lexical scoring |
| [src/searcher.py](./src/searcher.py) | Method routing, fusion, and reranking |
| [src/dense_retriever.py](./src/dense_retriever.py) · [src/splade_retriever.py](./src/splade_retriever.py) | Neural retrieval |
| [run_eval.py](./run_eval.py) · [src/evaluator.py](./src/evaluator.py) | Run generation and metrics |
| [app_bm25.py](./app_bm25.py) · [app.py](./app.py) | Lightweight and full interfaces |

## Research scope

This is a research/coursework prototype. The next evaluation milestone is a versioned run bundle with corpus/split identifiers, dependency versions, hardware, candidate counts, and per-query metrics. Method comparisons should use matching splits and settings.
