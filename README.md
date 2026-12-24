# `rag-rate` — Companion Scripts & Production RAG Safeguards

Companion scripts and reproducibility utilities for the **`rag_rate` Enterprise RAG & Business Agents Field Notes** benchmark series by **Wilson Li (`@windkit`)**.

- **Open Benchmark Dataset (`50 → 500 → 5,000` Wild Office Files, `500` Trilingual EN/ZH/JA Queries):** [huggingface.co/datasets/windkit/smb-office-v1](https://huggingface.co/datasets/windkit/smb-office-v1)
- **Main Series — Post 1 (English / Medium):** [Why Small RAG Benchmarks (and MTEB) Lie: Scaling From 50 to 5,000 Wild Office Files](https://medium.com/@windkit/why-small-rag-benchmarks-and-mteb-lie-scaling-from-50-to-5-000-wild-office-files-2e3b0b23bd96)
- **本編シリーズ 第1回（日本語 / note.com）:** [なぜ小規模RAG検証とMTEBスコアは本番で裏切るのか：50・500・5,000ファイル（120万チャンク）実測](https://note.com/windkit/n/n32c2a37827db)

- **Side Story 1 (English / Medium):** [HTTP 200 OK, Wrong Vectors: Early Runtime Bugs and the Re-Index Trap in Self-Hosted RAG](https://medium.com/@windkit/http-200-ok-wrong-vectors-early-ollama-bugs-and-the-re-index-trap-2d3090a668cc)
- **番外編 1（日本語 / note.com）:** [HTTP 200 OK のまま誤ベクトルを返す罠：初期ランタイムの計算バグと再インデックス問題](https://note.com/windkit/n/n862fbe8edd38)

---

## Included Tools

### 1. `scripts/embedding_canary.py` — 2-Second CI Runtime Upgrade & Math Canary

OpenAI-compatible `/v1/embeddings` responses omit runtime version, pooling mode (`LAST` vs. `MEAN`), and normalization flags — and vector databases (`Qdrant`, `pgvector`, `Milvus`, `Weaviate`) validate vector dimension (`dim`) alone. When a serving runtime upgrade fixes an earlier numerical bug (for example, `Ollama 0.12.5 → 0.40.18` lifting `embeddinggemma:300m` recall by `+35.7 pp` while landing at `cos = 0.308–0.670` against `0.12.5` vectors), an in-place container swap silently breaks live retrieval against existing vector indexes with `HTTP 200 OK` and zero error logs.

`scripts/embedding_canary.py` works across **Ollama, Hugging Face TEI, vLLM, `llama.cpp` (`llama-server`), and Infinity** with only `httpx` and `numpy`:

```bash
# Clone and run with uv (or pip install httpx numpy):
git clone https://github.com/windkit/rag-rate.git
cd rag-rate

# 1. Record your active production vector baseline once (~2 seconds):
uv run python scripts/embedding_canary.py --mode record \
    --models qwen3-embedding:latest embeddinggemma:300m bge-m3:latest \
    --out configs/embedding_canary_baseline.json

# 2. Gate every container / binary upgrade in CI (exits 2 if cos < 0.999):
uv run python scripts/embedding_canary.py --mode verify \
    --baseline configs/embedding_canary_baseline.json --min-cos 0.999
```

Point `--base-url` at any OpenAI-compatible on-premises server:

```bash
# Hugging Face TEI (auto-reads GET /info), vLLM (GET /version), llama-server (GET /props), or Infinity (GET /models):
uv run python scripts/embedding_canary.py --mode record \
    --base-url http://localhost:8080 \
    --models Qwen/Qwen3-Embedding-8B \
    --out configs/tei_canary_baseline.json
```

**Exit codes:**
- `0` — Vector output (`cos >= 0.999`), semantic positive-vs-negative separation (EN / JA / Cross-Lingual), and whitespace-padded table latency (`Ollama #12508` regression guard) all passed; safe for in-place rollout.
- `2` — Vector output changed or failed sanity checks; block in-place swap and trigger a blue-green full re-index.

---

### 2. `scripts/day1_reference_check.py` — Day-1 Onboarding Verification vs. `sentence-transformers`

Before indexing hundreds of thousands of chunks on a newly released embedding architecture, verify `5` trilingual + whitespace-table sample texts against the official Hugging Face `sentence-transformers` reference (`cos >= 0.99`):

```bash
uv run --with sentence-transformers --with httpx --with numpy \
    python scripts/day1_reference_check.py \
    --base-url http://localhost:11434 \
    --server-model embeddinggemma:300m \
    --hf-model google/embeddinggemma-300m \
    --min-cos 0.99
```

---

## License & Disclaimer

Licensed under the [Apache License 2.0](./LICENSE).

*All code, benchmark designs, results, and opinions in this repository are personal and do not represent any employer.*
