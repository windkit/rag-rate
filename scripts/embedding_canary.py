"""2-Second Embedding Runtime Upgrade & Math Canary for Self-Hosted RAG.

Supports all 5 major on-premises OpenAI-compatible `/v1/embeddings` servers:
  - Ollama            (default: http://localhost:11434  | version via GET /api/version)
  - Hugging Face TEI  (e.g.     http://localhost:8080   | version via GET /info)
  - vLLM              (e.g.     http://localhost:8000   | version via GET /version)
  - llama.cpp server  (e.g.     http://localhost:8081   | version via GET /props)
  - Infinity          (e.g.     http://localhost:7997   | version via GET /models)

Runs 100% standalone with only `httpx` and `numpy` (and optionally integrates with
`rag_rate` when installed inside the full benchmark workspace).

Usage:
  # 1. Record a verified baseline snapshot on your active serving runtime:
  uv run python scripts/embedding_canary.py --mode record \
      --models qwen3-embedding:latest embeddinggemma:300m bge-m3:latest \
      --out configs/embedding_canary_baseline.json

  # 2. Gate every container / binary upgrade in CI (exits 2 if vectors shift):
  uv run python scripts/embedding_canary.py --mode verify \
      --baseline configs/embedding_canary_baseline.json --min-cos 0.999

  # Point at TEI, vLLM, llama-server, Infinity, or a remote Ollama host:
  uv run python scripts/embedding_canary.py --mode record \
      --base-url http://localhost:8080 --models Qwen/Qwen3-Embedding-8B \
      --out configs/tei_canary_baseline.json

Exit codes:
  0  All tested models passed cosine stability (>= --min-cos) and sanity checks.
  2  Vector change or sanity failure detected -> block in-place swap & blue-green re-index!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt

try:
    from rag_rate import load_dotenv as _rr_load_dotenv
    from rag_rate.cloud_providers import OpenAICompatCloudAdapter as _RROpenAIAdapter
except ImportError:  # Standalone execution outside full rag_rate package
    _rr_load_dotenv = None
    _RROpenAIAdapter = None  # type: ignore[assignment,misc]

DEFAULT_MODELS: list[str] = [
    "qwen3-embedding:latest",
    "qwen3-embedding:4b",
    "qwen3-embedding:0.6b",
    "embeddinggemma:300m",
    "bge-m3:latest",
    "hf.co/Ralriki/multilingual-e5-large-instruct-GGUF:Q8_0",
    "nomic-embed-text-v2-moe:latest",
    "snowflake-arctic-embed2:latest",
    "granite-embedding:278m",
]


@dataclass(frozen=True)
class CanaryProbe:
    probe_id: str
    is_query: bool
    text: str


# Fixed multilingual + whitespace-heavy PDF table stress probes (catches pooling, attention,
# EOS-token, prefix, and Ollama #12508 consecutive-whitespace latency regressions).
CANARY_PROBES: tuple[CanaryProbe, ...] = (
    CanaryProbe(
        probe_id="en_q",
        is_query=True,
        text="What was eBay's operating cash flow and free cash flow in Q3 2024?",
    ),
    CanaryProbe(
        probe_id="en_pos",
        is_query=False,
        text=(
            "eBay Inc. Condensed Consolidated Statements of Cash Flows (Q3 2024): "
            "Net cash provided by operating activities was $755 million, capital expenditures "
            "were $109 million, resulting in free cash flow of $646 million."
        ),
    ),
    CanaryProbe(
        probe_id="en_neg",
        is_query=False,
        text=(
            "Employee Onboarding Handbook — Section 4: Ergonomic desk stipends and "
            "commuter rail pass reimbursements must be submitted before the 25th of each month."
        ),
    ),
    CanaryProbe(
        probe_id="ja_q",
        is_query=True,
        text="個人情報保護委員会のガイドラインにおける漏えい等報告の速報期限はいつまでですか？",
    ),
    CanaryProbe(
        probe_id="ja_pos",
        is_query=False,
        text=(
            "個人情報保護委員会 ガイドライン（通則編）：個人データの漏えい等が発生した場合、"
            "個人情報取扱事業者は事態を知った後、速やかに（概ね3〜5日以内を目安として）"
            "委員会へ速報を行い、30日以内（不正目的の場合は60日以内）に確報を提出しなければならない。"
        ),
    ),
    CanaryProbe(
        probe_id="ja_neg",
        is_query=False,
        text=(
            "環境省 気象観測設備の保守点検マニュアル：屋外センサーの防塵フィルターは"
            "四半期ごとに純水で洗浄し、乾燥後に所定トルクで固定すること。"
        ),
    ),
    CanaryProbe(
        probe_id="zh_q",
        is_query=True,
        text="本公司2025年度第三季度营业收入与归属于母公司股东的净利润同比增长率分别是多少？",
    ),
    CanaryProbe(
        probe_id="zh_pos",
        is_query=False,
        text=(
            "2025年第三季度财务报告摘要：报告期内公司实现营业收入人民币42.8亿元，同比增长14.6%；"
            "归属于母公司股东的净利润为6.15亿元，同比增长18.2%。"
        ),
    ),
    CanaryProbe(
        probe_id="xl_en_to_ja_q",
        is_query=True,
        text=(
            "Under Japan's Personal Information Protection Commission guidelines, "
            "what is the deadline for submitting an initial and final data breach report?"
        ),
    ),
    CanaryProbe(
        probe_id="table_ws_stress",
        is_query=False,
        text=(
            "EDINET Daily Filing Register     2022-12-09          "
            "docID     edinetCode     secCode     filerName               periodStart     periodEnd\n"
            "S100PR12      E02356        66560     Inspec Inc.             2022-08-01      2022-10-31\n"
            "S100PR19      E04102        39120     Mobile Factory          2022-01-01      2022-09-30\n"
            "S100PR25      E31584        70470     Port Inc.               2022-04-01      2022-09-30"
        ),
    ),
)


@dataclass
class SemanticSanityReport:
    en_gap: float
    ja_gap: float
    xl_gap: float
    en_pos_cos: float
    en_neg_cos: float
    ja_pos_cos: float
    ja_neg_cos: float
    xl_pos_cos: float
    xl_neg_cos: float


@dataclass
class ModelDriftResult:
    model_id: str
    baseline_ollama_version: str
    current_ollama_version: str
    dim_match: bool
    finite_and_unit: bool
    min_cos: float
    mean_cos: float
    worst_probe: str
    max_abs_diff: float
    table_stress_ms: float
    semantic_gaps: SemanticSanityReport
    status: str
    reason: str


def _load_env_fallback() -> None:
    if _rr_load_dotenv is not None:
        _rr_load_dotenv()
        return
    env_path = Path(".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _apply_official_prefix(text: str, *, model_id: str, is_query: bool) -> str:
    """Apply empirically verified query/document prefixes in standalone mode."""
    low = model_id.lower()
    if "qwen3-embedding" in low:
        if is_query:
            return (
                "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
                f"Query:{text}"
            )
        return text
    if "embeddinggemma" in low:
        return f"task: search result | query: {text}" if is_query else f"title: none | text: {text}"
    if "arctic-embed" in low:
        return f"Represent this sentence for searching relevant passages: {text}" if is_query else text
    return text


class StandaloneEmbedClient:
    """Zero-dependency OpenAI-compatible `/v1/embeddings` client across 5 on-prem runtimes."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        use_prefixes: bool = True,
    ) -> None:
        raw_url = (
            base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or os.environ.get("OLLAMA_HOST")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://localhost:11434"
        ).rstrip("/")
        if not raw_url.startswith(("http://", "https://")):
            raw_url = f"http://{raw_url}"
        self.root_url = raw_url[:-3] if raw_url.endswith("/v1") else raw_url
        self.v1_url = f"{self.root_url}/v1"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or "local"
        self.use_prefixes = use_prefixes
        self._cached_runtime_version: str | None = None

    def _ollama_root_url(self) -> str:
        return self.root_url

    async def fetch_ollama_version(self) -> str | None:
        """Probe runtime version across Ollama, TEI, vLLM, llama.cpp, and Infinity."""
        if self._cached_runtime_version is not None:
            return self._cached_runtime_version
        probes: tuple[tuple[str, str], ...] = (
            ("ollama", "/api/version"),
            ("tei", "/info"),
            ("vllm", "/version"),
            ("llamacpp", "/props"),
            ("infinity", "/models"),
        )
        async with httpx.AsyncClient(timeout=4.0) as client:
            for runtime_name, path in probes:
                try:
                    resp = await client.get(f"{self.root_url}{path}")
                    if resp.status_code != 200:
                        continue
                    data = resp.json()
                    if not isinstance(data, dict):
                        continue
                    if runtime_name == "ollama" and "version" in data:
                        self._cached_runtime_version = str(data["version"])
                        return self._cached_runtime_version
                    if runtime_name == "tei" and ("version" in data or "model_id" in data):
                        ver = data.get("version") or data.get("sha") or "unknown"
                        self._cached_runtime_version = f"tei/{ver}"
                        return self._cached_runtime_version
                    if runtime_name == "vllm" and "version" in data:
                        self._cached_runtime_version = f"vllm/{data['version']}"
                        return self._cached_runtime_version
                    if runtime_name == "llamacpp" and (
                        "build_info" in data or "default_generation_settings" in data
                    ):
                        ver = data.get("build_info") or "llamacpp"
                        self._cached_runtime_version = f"llamacpp/{ver}"
                        return self._cached_runtime_version
                    if runtime_name == "infinity" and "data" in data:
                        items = data.get("data") or []
                        if items and isinstance(items[0], dict) and "backend" in items[0]:
                            self._cached_runtime_version = f"infinity/{items[0].get('owned_by', 'oss')}"
                            return self._cached_runtime_version
                except Exception:
                    continue
        return None

    async def embed_texts(
        self,
        texts: list[str],
        *,
        is_query: bool,
        model_id: str,
    ) -> tuple[npt.NDArray[np.float32], int, str, Any]:
        payload_inputs = (
            [_apply_official_prefix(t, model_id=model_id, is_query=is_query) for t in texts]
            if self.use_prefixes
            else list(texts)
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.v1_url}/embeddings",
                headers=headers,
                json={"model": model_id, "input": payload_inputs},
            )
            resp.raise_for_status()
            body = resp.json()

        items = sorted(body.get("data", []), key=lambda x: int(x.get("index", 0)))
        mat = np.asarray([it["embedding"] for it in items], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.maximum(norms, np.float32(1e-12))
        mat = (mat / norms).astype(np.float32)

        ver = await self.fetch_ollama_version()
        if ver:
            stamp = f"{model_id} ({ver if '/' in ver else f'ollama/{ver}'})"
        else:
            stamp = model_id
        tokens = int((body.get("usage") or {}).get("prompt_tokens") or 0)
        return mat, tokens, stamp, None


def _cosine(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> float:
    if a.shape != b.shape:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_semantic_gaps(vecs_by_id: dict[str, list[float]]) -> SemanticSanityReport:
    """Compute positive-minus-negative cosine separation across EN, JA, and Cross-Lingual pairs."""
    arr = {k: np.asarray(v, dtype=np.float32) for k, v in vecs_by_id.items()}
    en_pos = _cosine(arr["en_q"], arr["en_pos"])
    en_neg = _cosine(arr["en_q"], arr["en_neg"])
    ja_pos = _cosine(arr["ja_q"], arr["ja_pos"])
    ja_neg = _cosine(arr["ja_q"], arr["ja_neg"])
    xl_pos = _cosine(arr["xl_en_to_ja_q"], arr["ja_pos"])
    xl_neg = _cosine(arr["xl_en_to_ja_q"], arr["ja_neg"])
    return SemanticSanityReport(
        en_gap=round(en_pos - en_neg, 4),
        ja_gap=round(ja_pos - ja_neg, 4),
        xl_gap=round(xl_pos - xl_neg, 4),
        en_pos_cos=round(en_pos, 4),
        en_neg_cos=round(en_neg, 4),
        ja_pos_cos=round(ja_pos, 4),
        ja_neg_cos=round(ja_neg, 4),
        xl_pos_cos=round(xl_pos, 4),
        xl_neg_cos=round(xl_neg, 4),
    )


def compare_canary_vectors(
    *,
    model_id: str,
    baseline_entry: dict[str, Any],
    current_vecs: dict[str, list[float]],
    current_ollama_version: str,
    table_stress_ms: float,
    min_cos_threshold: float = 0.999,
    max_table_ms: float = 5000.0,
    min_semantic_gap: float = 0.05,
) -> ModelDriftResult:
    """Compare live probe vectors against a recorded baseline and flag runtime math changes."""
    base_vecs: dict[str, list[float]] = baseline_entry["vectors"]
    base_ver = str(baseline_entry.get("ollama_version") or "unknown")
    gaps = compute_semantic_gaps(current_vecs)

    # Check NaN/Inf/zero-norm
    finite_and_unit = True
    for vec in current_vecs.values():
        v = np.asarray(vec, dtype=np.float32)
        if not np.all(np.isfinite(v)) or abs(float(np.linalg.norm(v)) - 1.0) > 1e-2:
            finite_and_unit = False
            break

    shared_ids = [p.probe_id for p in CANARY_PROBES if p.probe_id in base_vecs and p.probe_id in current_vecs]
    cos_by_probe: dict[str, float] = {}
    max_abs_diff = 0.0
    dim_match = True
    for pid in shared_ids:
        v_old = np.asarray(base_vecs[pid], dtype=np.float32)
        v_new = np.asarray(current_vecs[pid], dtype=np.float32)
        if v_old.shape != v_new.shape:
            dim_match = False
            cos_by_probe[pid] = 0.0
            continue
        cos_by_probe[pid] = _cosine(v_old, v_new)
        diff = float(np.max(np.abs(v_old - v_new)))
        if diff > max_abs_diff:
            max_abs_diff = diff

    if cos_by_probe:
        worst_probe = min(cos_by_probe, key=lambda k: cos_by_probe[k])
        min_cos = cos_by_probe[worst_probe]
        mean_cos = float(sum(cos_by_probe.values()) / len(cos_by_probe))
    else:
        worst_probe = "none"
        min_cos = 0.0
        mean_cos = 0.0

    reasons: list[str] = []
    if not dim_match:
        reasons.append("vector dimension changed")
    if not finite_and_unit:
        reasons.append("non-finite or non-unit vector detected")
    if min_cos < min_cos_threshold:
        reasons.append(f"min_cos={min_cos:.4f} < {min_cos_threshold:.4f} ({worst_probe})")
    if table_stress_ms > max_table_ms:
        reasons.append(f"table_stress_ms={table_stress_ms:.0f}ms > {max_table_ms:.0f}ms")
    if min(gaps.en_gap, gaps.ja_gap, gaps.xl_gap) < min_semantic_gap:
        reasons.append(
            f"weak semantic gap (EN={gaps.en_gap:+.3f}, JA={gaps.ja_gap:+.3f}, XL={gaps.xl_gap:+.3f})"
        )

    status = "PASS" if not reasons else "DRIFT_DETECTED"
    reason = "OK (safe for in-place upgrade)" if not reasons else "; ".join(reasons)
    return ModelDriftResult(
        model_id=model_id,
        baseline_ollama_version=base_ver,
        current_ollama_version=current_ollama_version,
        dim_match=dim_match,
        finite_and_unit=finite_and_unit,
        min_cos=round(min_cos, 6),
        mean_cos=round(mean_cos, 6),
        worst_probe=worst_probe,
        max_abs_diff=round(max_abs_diff, 6),
        table_stress_ms=round(table_stress_ms, 1),
        semantic_gaps=gaps,
        status=status,
        reason=reason,
    )


def _build_adapter(base_url: str | None, api_key: str | None, no_prefixes: bool) -> Any:
    if _RROpenAIAdapter is not None and base_url is None and not no_prefixes:
        return _RROpenAIAdapter.for_provider("ollama")
    return StandaloneEmbedClient(base_url=base_url, api_key=api_key, use_prefixes=not no_prefixes)


async def _fetch_model_digest(adapter: Any, model_id: str) -> str:
    """Query Ollama /api/tags (or TEI /info) to capture installed weights digest (best effort)."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{adapter._ollama_root_url()}/api/tags")
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                for item in models:
                    name = str(item.get("name") or "")
                    if name == model_id or (":" not in model_id and name == f"{model_id}:latest"):
                        return str(item.get("digest") or "")
            info_resp = await client.get(f"{adapter._ollama_root_url()}/info")
            if info_resp.status_code == 200:
                info_data = info_resp.json()
                if isinstance(info_data, dict) and info_data.get("model_sha"):
                    return str(info_data["model_sha"])
    except Exception:
        pass
    return ""


async def _probe_model(
    adapter: Any, model_id: str
) -> tuple[dict[str, list[float]], str, str, float, int]:
    """Embed all canary probes for one model and measure whitespace-table stress latency."""
    queries = [p for p in CANARY_PROBES if p.is_query]
    docs = [p for p in CANARY_PROBES if not p.is_query and p.probe_id != "table_ws_stress"]
    stress = [p for p in CANARY_PROBES if p.probe_id == "table_ws_stress"][0]

    q_mat, _, snap_q, _ = await adapter.embed_texts(
        [p.text for p in queries], is_query=True, model_id=model_id
    )
    d_mat, _, _, _ = await adapter.embed_texts(
        [p.text for p in docs], is_query=False, model_id=model_id
    )

    t0 = time.perf_counter()
    s_mat, _, _, _ = await adapter.embed_texts(
        [stress.text], is_query=False, model_id=model_id
    )
    stress_ms = (time.perf_counter() - t0) * 1000.0

    vecs: dict[str, list[float]] = {}
    for idx, p in enumerate(queries):
        vecs[p.probe_id] = [round(float(x), 7) for x in q_mat[idx].tolist()]
    for idx, p in enumerate(docs):
        vecs[p.probe_id] = [round(float(x), 7) for x in d_mat[idx].tolist()]
    vecs[stress.probe_id] = [round(float(x), 7) for x in s_mat[0].tolist()]

    ollama_ver = await adapter.fetch_ollama_version() or "unknown"
    dim = int(q_mat.shape[1])
    return vecs, snap_q, ollama_ver, stress_ms, dim


async def _run_record(
    models: list[str],
    out_path: Path,
    base_url: str | None = None,
    api_key: str | None = None,
    no_prefixes: bool = False,
) -> int:
    adapter = _build_adapter(base_url, api_key, no_prefixes)
    runtime_ver = await adapter.fetch_ollama_version() or "unknown"
    print(f"[canary:record] Connected to runtime={runtime_ver} ({adapter._ollama_root_url()})")

    entries: dict[str, Any] = {}
    for model_id in models:
        print(f"  probing {model_id} ...", end=" ", flush=True)
        vecs, snap, ver, stress_ms, dim = await _probe_model(adapter, model_id)
        digest = await _fetch_model_digest(adapter, model_id)
        gaps = compute_semantic_gaps(vecs)
        entries[model_id] = {
            "model_id": model_id,
            "model_version_stamp": snap,
            "ollama_version": ver,
            "model_digest": digest,
            "vector_dim": dim,
            "table_stress_ms": round(stress_ms, 1),
            "semantic_gaps": asdict(gaps),
            "vectors": vecs,
        }
        print(
            f"dim={dim} | table={stress_ms:.0f}ms | "
            f"gaps EN={gaps.en_gap:+.3f} JA={gaps.ja_gap:+.3f} XL={gaps.xl_gap:+.3f}"
        )

    payload = {
        "schema_version": "1.0",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "ollama_version": runtime_ver,
        "probe_ids": [p.probe_id for p in CANARY_PROBES],
        "models": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[canary:record] Wrote {len(entries)} model baselines -> {out_path}")
    return 0


async def _run_verify(
    baseline_path: Path,
    models_filter: list[str] | None,
    min_cos: float,
    max_table_ms: float,
    base_url: str | None = None,
    api_key: str | None = None,
    no_prefixes: bool = False,
) -> int:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_models: dict[str, Any] = baseline.get("models", {})
    target_models = models_filter if models_filter else list(base_models.keys())

    adapter = _build_adapter(base_url, api_key, no_prefixes)
    cur_ver = await adapter.fetch_ollama_version() or "unknown"
    base_ver = str(baseline.get("ollama_version") or "unknown")
    print(
        f"[canary:verify] Baseline runtime={base_ver} -> Current runtime={cur_ver} "
        f"(min_cos>={min_cos}, max_table_ms<={max_table_ms:.0f}ms)"
    )

    results: list[ModelDriftResult] = []
    for model_id in target_models:
        if model_id not in base_models:
            print(f"  SKIP {model_id}: not found in {baseline_path}")
            continue
        vecs, _, ver, stress_ms, _ = await _probe_model(adapter, model_id)
        res = compare_canary_vectors(
            model_id=model_id,
            baseline_entry=base_models[model_id],
            current_vecs=vecs,
            current_ollama_version=ver,
            table_stress_ms=stress_ms,
            min_cos_threshold=min_cos,
            max_table_ms=max_table_ms,
        )
        results.append(res)

    print("\n" + "-" * 116)
    print(
        f"{'Model':54s} | {'MinCos':8s} | {'MeanCos':8s} | {'TableMs':8s} | {'EN/JA/XL Gap':19s} | Status"
    )
    print("-" * 116)
    any_fail = False
    for r in results:
        if r.status != "PASS":
            any_fail = True
        g = r.semantic_gaps
        gap_s = f"{g.en_gap:+.2f}/{g.ja_gap:+.2f}/{g.xl_gap:+.2f}"
        print(
            f"{r.model_id:54s} | {r.min_cos:8.5f} | {r.mean_cos:8.5f} | "
            f"{r.table_stress_ms:7.0f}ms | {gap_s:19s} | {r.status}"
        )
        if r.status != "PASS":
            print(f"    -> {r.reason}")
    print("-" * 116)

    if any_fail:
        print(
            "[canary:verify] VECTOR CHANGE DETECTED: Block in-place container swap against existing vector DBs. "
            "Run a blue-green full re-index for affected models."
        )
        return 2
    print("[canary:verify] ALL PASSED: Vector output is consistent across all probes.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_env_fallback()
    parser = argparse.ArgumentParser(
        description="2-Second Embedding Runtime Upgrade & Math Canary (Ollama / TEI / vLLM / llama.cpp / Infinity)"
    )
    parser.add_argument(
        "--mode",
        choices=("record", "verify"),
        required=True,
        help="'record' captures baseline vectors; 'verify' checks current server against baseline.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Serving base URL (defaults to OLLAMA_BASE_URL / OPENAI_BASE_URL / http://localhost:11434).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key for protected endpoints.",
    )
    parser.add_argument(
        "--no-prefixes",
        action="store_true",
        help="Disable built-in official query/document prefixes in standalone mode.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model tags to probe (defaults to all 9 benchmarked local embedders in record mode).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("configs/embedding_canary_baseline.json"),
        help="Output JSON path for --mode record.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("configs/embedding_canary_baseline.json"),
        help="Baseline JSON path for --mode verify.",
    )
    parser.add_argument(
        "--min-cos",
        type=float,
        default=0.999,
        help="Minimum required cosine similarity vs. baseline for PASS (default: 0.999).",
    )
    parser.add_argument(
        "--max-table-ms",
        type=float,
        default=5000.0,
        help="Maximum allowed latency (ms) on the whitespace-heavy table stress probe.",
    )
    args = parser.parse_args(argv)

    if args.mode == "record":
        models = args.models if args.models else list(DEFAULT_MODELS)
        return asyncio.run(
            _run_record(
                models,
                args.out,
                base_url=args.base_url,
                api_key=args.api_key,
                no_prefixes=args.no_prefixes,
            )
        )
    return asyncio.run(
        _run_verify(
            args.baseline,
            args.models,
            args.min_cos,
            args.max_table_ms,
            base_url=args.base_url,
            api_key=args.api_key,
            no_prefixes=args.no_prefixes,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
