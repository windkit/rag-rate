"""Day-1 Embedding Server Onboarding Check vs. Official Hugging Face Reference.

Catches early-support runtime math bugs (e.g., Ollama 0.12.5 EOS/mask bugs, TEI < 1.10.1
batch causal-mask bug #883, or vLLM MEAN-vs-LAST pooling fallbacks) BEFORE you index your
enterprise corpus behind HTTP 200 OK.

Usage:
  uv run --with sentence-transformers --with httpx --with numpy \
      python scripts/day1_reference_check.py \
      --base-url http://localhost:11434 \
      --server-model embeddinggemma:300m \
      --hf-model google/embeddinggemma-300m \
      --min-cos 0.99
"""

from __future__ import annotations

import argparse
import sys

import httpx
import numpy as np

SAMPLE_PROBES: tuple[str, ...] = (
    "eBay Q3 2024 net cash provided by operating activities was $755 million and free cash flow was $646 million.",
    "個人情報保護委員会ガイドライン：個人データの漏えい発生時は概ね3〜5日以内に速報、30日以内に確報を提出すること。",
    "2025年第三季度财务报告摘要：公司实现营业收入人民币42.8亿元，同比增长14.6%。",
    "Under Japan's Personal Information Protection Commission guidelines, when are initial breach reports due?",
    "EDINET Filing Register     docID     secCode     filerName               periodEnd\nS100PR12      66560     Inspec Inc.             2022-10-31",
)


def _l2_norm(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (mat / norms).astype(np.float32)


def fetch_server_vectors(base_url: str, model: str, texts: list[str], api_key: str) -> np.ndarray:
    root = base_url.rstrip("/")
    v1 = root if root.endswith("/v1") else f"{root}/v1"
    resp = httpx.post(
        f"{v1}/embeddings",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "input": texts},
        timeout=60.0,
    )
    resp.raise_for_status()
    items = sorted(resp.json().get("data", []), key=lambda x: int(x.get("index", 0)))
    return _l2_norm(np.asarray([it["embedding"] for it in items], dtype=np.float32))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare on-premises /v1/embeddings output against official sentence-transformers reference."
    )
    parser.add_argument("--base-url", default="http://localhost:11434", help="On-prem server URL.")
    parser.add_argument("--api-key", default="local", help="Optional Bearer API key.")
    parser.add_argument("--server-model", required=True, help="Model name served on --base-url.")
    parser.add_argument("--hf-model", required=True, help="Official Hugging Face model ID.")
    parser.add_argument("--min-cos", type=float, default=0.99, help="Minimum cosine threshold (default: 0.99).")
    args = parser.parse_args(argv)

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
    except ImportError:
        print(
            "Install sentence-transformers for Day-1 reference comparison:\n"
            "  uv run --with sentence-transformers --with httpx --with numpy python scripts/day1_reference_check.py ...",
            file=sys.stderr,
        )
        return 1

    texts = list(SAMPLE_PROBES)
    print(f"[day1-check] Loading official reference '{args.hf_model}' via sentence-transformers ...")
    ref_encoder = SentenceTransformer(args.hf_model, trust_remote_code=True)
    ref_vecs = _l2_norm(np.asarray(ref_encoder.encode(texts, normalize_embeddings=True), dtype=np.float32))

    print(f"[day1-check] Querying on-prem server '{args.base_url}' (model='{args.server_model}') ...")
    srv_vecs = fetch_server_vectors(args.base_url, args.server_model, texts, args.api_key)

    if ref_vecs.shape != srv_vecs.shape:
        print(f"[day1-check] FAIL: Dimension mismatch! HF={ref_vecs.shape} vs Server={srv_vecs.shape}")
        return 2

    cosines = [float(np.dot(ref_vecs[i], srv_vecs[i])) for i in range(len(texts))]
    min_c = min(cosines)
    mean_c = sum(cosines) / len(cosines)
    for idx, c in enumerate(cosines, 1):
        flag = "OK" if c >= args.min_cos else "MISMATCH"
        print(f"  Probe {idx}: cos(HF, server) = {c:.5f} [{flag}]")
    print(f"[day1-check] Summary: min_cos={min_c:.5f} | mean_cos={mean_c:.5f} (threshold >= {args.min_cos})")

    if min_c < args.min_cos:
        print(
            "[day1-check] FAIL: Server vector math diverges from official reference! "
            "Check runtime version, pooling mode (LAST vs MEAN), and attention-mask bugfixes before indexing."
        )
        return 2
    print("[day1-check] PASS: On-prem server matches official reference vector space.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
