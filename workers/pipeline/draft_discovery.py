"""Pure-stdlib auto-discovery for tiny matching speculative draft models (Apple MLX & PyTorch).

Zero `torch` or `mlx` import at module load time so Apple Silicon MLX workers (without PyTorch)
and PyTorch workers alike can discover & verify matching same-tokenizer draft models on Hugging Face.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

# Verified tiny same-tokenizer draft models (exact vocab match, safetensors-only, ~300-700 MB in 4-bit MLX).
CURATED_AUTO_DRAFT_MAP: Dict[str, str] = {
    "qwen3-32b": "Qwen/Qwen3-0.6B",
    "qwen3-14b": "Qwen/Qwen3-0.6B",
    "qwen3-8b": "Qwen/Qwen3-0.6B",
    "qwen3-4b": "Qwen/Qwen3-0.6B",
    "qwen3-30b-a3b": "Qwen/Qwen3-0.6B",
    "qwen3-235b-a22b": "Qwen/Qwen3-0.6B",
    "qwen3-coder-480b-a35b-instruct": "Qwen/Qwen3-0.6B",
    "qwen2.5-72b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-32b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-14b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-coder-32b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "llama-3.3-70b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3.1-70b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3.1-8b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "gemma-3-27b-it": "google/gemma-3-1b-it",
    "gemma-3-12b-it": "google/gemma-3-1b-it",
    "deepseek-r1-distill-qwen-32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-r1-distill-qwen-14b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
}


def _http_json(url: str, timeout: float = 4.0) -> Optional[Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "sidecar/3.1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _infer_repo_from_model_dir(model_dir: str) -> Optional[str]:
    p = Path(model_dir).resolve()
    for part in p.parts:
        if part.startswith("models--"):
            bits = part[len("models--") :].split("--")
            if len(bits) >= 2:
                return f"{bits[0]}/{'-'.join(bits[1:])}" if len(bits) > 2 else f"{bits[0]}/{bits[1]}"
    return None


def _lookup_curated_draft(inferred_repo: str, model_dir: str) -> Optional[str]:
    short = (inferred_repo.split("/")[-1] if inferred_repo else Path(model_dir).name).lower().strip()
    if not short:
        return None
    if short in CURATED_AUTO_DRAFT_MAP:
        return CURATED_AUTO_DRAFT_MAP[short]
    # Match quantized / FP8 / MLX variants such as "Qwen3-32B-4bit" or "Qwen3-32B-FP8"
    for stem, draft_repo in CURATED_AUTO_DRAFT_MAP.items():
        if short.startswith(stem + "-") or short.startswith(stem + "_"):
            return draft_repo
    return None


def discover_auto_draft_repo(
    model_dir: str,
    repo_id: Optional[str] = None,
    timeout: float = 4.0,
) -> Optional[dict[str, Any]]:
    """Auto-discover a tiny verified `.safetensors` draft model sharing the exact tokenizer/vocab."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.exists():
        return None
    try:
        raw_target = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    tcfg = raw_target.get("text_config") or raw_target
    target_vocab = int(tcfg.get("vocab_size") or 0)
    if target_vocab <= 0:
        return None

    inferred = (repo_id or _infer_repo_from_model_dir(model_dir) or "").strip()
    cand_repo = _lookup_curated_draft(inferred, model_dir)
    if not cand_repo:
        return None
    # Never draft a model with itself
    if inferred.lower() == cand_repo.lower():
        return None

    # Verify vocab_size match (prefer local HF cache first so offline restarts work instantaneously!)
    cand_cfg: Optional[dict[str, Any]] = None
    try:
        from huggingface_hub import hf_hub_download

        local_cfg = hf_hub_download(cand_repo, "config.json", local_files_only=True)
        cand_cfg = json.loads(Path(local_cfg).read_text(encoding="utf-8"))
    except Exception:
        cand_cfg = _http_json(f"https://huggingface.co/{cand_repo}/resolve/main/config.json", timeout=timeout)

    if not isinstance(cand_cfg, dict):
        return None
    dcfg = cand_cfg.get("text_config") or cand_cfg
    if int(dcfg.get("vocab_size") or 0) != target_vocab:
        return None
    return {"repo_id": cand_repo, "vocab_size": target_vocab}


def download_auto_draft_repo(repo_id: str) -> str:
    """Download only config, tokenizer, and safetensors weights of a verified tiny draft model."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id,
        allow_patterns=["config.json", "generation_config.json", "*.safetensors", "model.safetensors.index.json", "tokenizer*"],
    )
