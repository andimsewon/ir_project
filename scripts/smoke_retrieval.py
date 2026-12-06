"""Exercise the real lexical retrieval pipeline on a tiny synthetic corpus.

Run from any directory: python scripts/smoke_retrieval.py
No benchmark data, network access, model weights, or third-party packages needed.
"""
from pathlib import Path
import math
import sys
import tempfile

# Direct script execution adds scripts/, so add the repository root for src imports.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexer import InvertedIndex
from src.ranker import BM25Ranker
from src.searcher import SearchEngine

DOCUMENTS = {
    "graph": "knowledge graph retrieval connects entities and relations",
    "vision": "computer vision detects damaged wood in photographs",
    "hive": "beehive sensors transmit temperature readings using radio",
}


def main():
    # Build via the same TSV interface used by the full corpus pipeline.
    with tempfile.TemporaryDirectory() as directory:
        corpus = Path(directory) / "documents.tsv"
        corpus.write_text(
            "doc_id\ttext\n"
            + "".join(f"{key}\t{text}\n" for key, text in DOCUMENTS.items()),
            encoding="utf-8",
        )
        index = InvertedIndex()
        index.build_from_file(str(corpus))

        # Verify save/load compatibility as well as an in-memory ranking.
        checkpoint = Path(directory) / "index.pkl"
        index.save(str(checkpoint))
        restored = InvertedIndex()
        restored.load(str(checkpoint))
        engine = SearchEngine(restored, BM25Ranker(restored))

        # Each query has one unambiguous synthetic match; these are smoke checks,
        # not claims about benchmark relevance or retrieval generalisation.
        for query, expected in [
            ("knowledge graph", "graph"),
            ("damaged wood", "vision"),
            ("beehive sensors", "hive"),
        ]:
            results = engine.search(query, method="bm25", top_k=3)["results"]
            if not results or results[0]["doc_id"] != expected:
                raise RuntimeError(f"Unexpected ranking for {query!r}: {results}")
            if not all(math.isfinite(result["score"]) for result in results):
                raise RuntimeError("Ranking contains a non-finite score")
            print(f"{query!r} -> {results[0]['doc_id']}")

        # Empty and unseen queries should produce no lexical hits.
        for query in ("", "zzzzunseentoken"):
            if engine.search(query, method="bm25")["results"]:
                raise RuntimeError(f"Expected no hits for {query!r}")
    print("PASS: indexing, persistence, ranking, and no-hit queries.")


if __name__ == "__main__":
    main()
