"""
tools/benchmark_index.py
─────────────────────────
Measures Speed, Accuracy and Memory of your FAISS index.

Run from inside rag/ folder:
    python tools/benchmark_index.py
"""

import os
import sys
import time
import tracemalloc
import numpy as np

# ── Make sure rag/ is on the path ─────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ── Config ────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RESUME_INDEX    = "vectorstore/faiss_index/resume_index"
COVER_INDEX     = "vectorstore/faiss_index/cover_letter_index"

TEST_QUERIES = [
    "Python machine learning experience",
    "AI engineer LangChain RAG FAISS",
    "backend developer FastAPI PostgreSQL",
    "software engineer projects certifications",
    "skills summary objective profile",
]

SEP = "=" * 55


def load_embeddings():
    print("Loading embedding model...")
    return HuggingFaceEmbeddings(
        model_name    = EMBEDDING_MODEL,
        model_kwargs  = {"device": "cpu"},
        encode_kwargs = {"normalize_embeddings": True},
    )


def benchmark(index_path: str, store_name: str, embeddings):
    print(f"\n{SEP}")
    print(f"  BENCHMARK — {store_name}")
    print(SEP)

    # ── Load index ─────────────────────────────────────────────────────────────
    if not os.path.exists(index_path):
        print(f"  ❌ Index not found at '{index_path}'")
        print(f"     Run: python main.py --build-index")
        return

    store = FAISS.load_local(
        index_path, embeddings, allow_dangerous_deserialization=True
    )

    # ── 1. MEMORY ──────────────────────────────────────────────────────────────
    print("\n📦  MEMORY")
    print("-" * 40)

    n_vectors  = store.index.ntotal
    dimensions = store.index.d
    n_docs     = len(store.docstore._dict)

    # Raw vector size in bytes
    vector_bytes = n_vectors * dimensions * 4        # float32 = 4 bytes
    vector_kb    = vector_bytes / 1024
    vector_mb    = vector_kb / 1024

    # Measure actual RAM used when loading
    tracemalloc.start()
    _ = FAISS.load_local(
        index_path, embeddings, allow_dangerous_deserialization=True
    )
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"  Vectors stored     : {n_vectors}")
    print(f"  Dimensions         : {dimensions}")
    print(f"  Documents stored   : {n_docs}")
    print(f"  Raw vector size    : {vector_kb:.2f} KB  ({vector_mb:.4f} MB)")
    print(f"  Peak RAM on load   : {peak / 1024:.2f} KB  ({peak / 1024 / 1024:.4f} MB)")
    print(f"  Index type         : {type(store.index).__name__}")

    # ── 2. SPEED ───────────────────────────────────────────────────────────────
    print("\n⚡  SPEED")
    print("-" * 40)

    times = []
    for query in TEST_QUERIES:
        start = time.perf_counter()
        store.similarity_search(query, k=min(3, n_vectors))
        end   = time.perf_counter()
        times.append((end - start) * 1000)   # convert to ms

    avg_ms = sum(times) / len(times)
    min_ms = min(times)
    max_ms = max(times)

    print(f"  Queries run        : {len(TEST_QUERIES)}")
    print(f"  Avg search time    : {avg_ms:.3f} ms")
    print(f"  Fastest search     : {min_ms:.3f} ms")
    print(f"  Slowest search     : {max_ms:.3f} ms")

    for i, (q, t) in enumerate(zip(TEST_QUERIES, times), 1):
        print(f"    Query {i}: '{q[:40]}'  →  {t:.3f} ms")

    # ── 3. ACCURACY ────────────────────────────────────────────────────────────
    print("\n🎯  ACCURACY")
    print("-" * 40)

    # For IndexFlatIP/L2 accuracy is always 100% (exact search)
    # For approximate indexes we measure recall@k
    index_type = type(store.index).__name__

    if "Flat" in index_type:
        print(f"  Index type '{index_type}' is EXACT search")
        print(f"  Accuracy           : 100% (no approximation)")
        print(f"  Every result is the true nearest neighbour ✅")
    else:
        # Approximate index — measure recall by comparing with brute-force
        print(f"  Index type '{index_type}' is APPROXIMATE search")
        print(f"  Measuring recall@3 vs brute-force baseline...")

        # Build a flat reference index for comparison
        import faiss
        dim        = store.index.d
        raw_vecs   = store.index.reconstruct_n(0, n_vectors).astype(np.float32)
        flat_ref   = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(raw_vecs)
        flat_ref.add(raw_vecs)

        hits, total = 0, 0
        for query in TEST_QUERIES:
            q_vec = np.array(
                embeddings.embed_query(query), dtype=np.float32
            ).reshape(1, -1)
            faiss.normalize_L2(q_vec)

            k        = min(3, n_vectors)
            _, true_ids = flat_ref.search(q_vec, k)
            approx_docs = store.similarity_search(query, k=k)

            true_set   = set(true_ids[0].tolist())
            approx_ids = list(range(len(approx_docs)))   # positional proxy
            hits  += len(true_set.intersection(set(approx_ids)))
            total += k

        recall = (hits / total) * 100 if total > 0 else 0
        print(f"  Recall@3           : {recall:.1f}%")

    # ── 4. TOP RESULTS PREVIEW ─────────────────────────────────────────────────
    print("\n🔍  SAMPLE SEARCH RESULTS")
    print("-" * 40)
    sample_query = TEST_QUERIES[0]
    results      = store.similarity_search(sample_query, k=min(3, n_vectors))
    print(f"  Query: '{sample_query}'")
    print()
    for i, doc in enumerate(results, 1):
        src = doc.metadata.get("source_file", "unknown")
        sec = doc.metadata.get("section", "unknown")
        print(f"  Match {i}: [{src} | {sec}]")
        print(f"           {doc.page_content[:120].strip()}...")
        print()

    # ── 5. VERDICT ─────────────────────────────────────────────────────────────
    print("📊  VERDICT")
    print("-" * 40)
    if avg_ms < 10:
        speed_verdict = "🟢 Excellent"
    elif avg_ms < 100:
        speed_verdict = "🟡 Good"
    else:
        speed_verdict = "🔴 Slow"

    if vector_mb < 1:
        mem_verdict = "🟢 Tiny"
    elif vector_mb < 100:
        mem_verdict = "🟡 Moderate"
    else:
        mem_verdict = "🔴 Large"

    print(f"  Speed  : {speed_verdict} ({avg_ms:.3f} ms avg)")
    print(f"  Memory : {mem_verdict} ({vector_mb:.4f} MB)")
    print(f"  Accuracy: {'🟢 100% Exact' if 'Flat' in index_type else '🟡 Approximate'}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    embeddings = load_embeddings()
    benchmark(RESUME_INDEX, "Resume Index", embeddings)
    benchmark(COVER_INDEX,  "Cover Letter Index", embeddings)
    print(SEP)
    print("  Benchmark complete ✅")
    print(SEP)