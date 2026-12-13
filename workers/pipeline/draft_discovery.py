"""Pure-stdlib auto-discovery for tiny matching speculative draft models (Apple MLX & PyTorch).

Zero `torch` or `mlx` import at module load time so Apple Silicon MLX workers (without PyTorch)
and PyTorch workers alike can discover & verify matching same-tokenizer draft models on Hugging Face.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

# Verified tiny same-tokenizer draft models (exact vocab match, safetensors-only, ~300-800 MB in 4-bit MLX).
CURATED_AUTO_DRAFT_MAP: Dict[str, str] = {
    "qwen3.5-397b-a17b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-122b-a10b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-35b-a3b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-27b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-9b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-4b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-2b": "Qwen/Qwen3.5-0.8B",
    "qwen3-32b": "Qwen/Qwen3-0.6B",
    "qwen3-14b": "Qwen/Qwen3-0.6B",
    "qwen3-8b": "Qwen/Qwen3-0.6B",
    "qwen3-4b": "Qwen/Qwen3-0.6B",
    "qwen3-30b-a3b": "Qwen/Qwen3-0.6B",
    "qwen3-235b-a22b": "Qwen/Qwen3-0.6B",
    "qwen3-coder-480b-a35b-instruct": "Qwen/Qwen3-0.6B",
    "qwen3-coder-30b-a3b-instruct": "Qwen/Qwen3-0.6B",
    "qwen2.5-72b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-32b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-14b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-coder-32b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "llama-3.3-70b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3.1-70b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3.1-8b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3.2-3b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "gemma-3-27b-it": "google/gemma-3-1b-it",
    "gemma-3-12b-it": "google/gemma-3-1b-it",
    "gemma-3-4b-it": "google/gemma-3-1b-it",
    "deepseek-r1-distill-qwen-32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-r1-distill-qwen-14b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
}

# Pre-quantized 4-bit MLX equivalents for instant zero-quantize-overhead startup on Apple Silicon & mlx-cuda.
CURATED_MLX_DRAFT_MAP: Dict[str, str] = {
    "Qwen/Qwen3.5-0.8B": "mlx-community/Qwen3.5-0.8B-4bit",
    "Qwen/Qwen3-0.6B": "mlx-community/Qwen3-0.6B-4bit",
    "Qwen/Qwen2.5-0.5B-Instruct": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    "meta-llama/Llama-3.2-1B-Instruct": "mlx-community/Llama-3.2-1B-Instruct-4bit",
    "google/gemma-3-1b-it": "mlx-community/gemma-3-1b-it-4bit",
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


def _find_cached_vocab_draft(model_dir: str, target_vocab: int, target_hidden: int) -> Optional[str]:
    """Generic fallback: scan local HF cache for a much smaller model with exact matching vocab_size."""
    hub_root = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    if not hub_root.is_dir():
        return None
    target_resolved = str(Path(model_dir).resolve())
    best: Optional[tuple[int, str]] = None
    for d in hub_root.glob("models--*/snapshots/*"):
        if str(d.resolve()) == target_resolved:
            continue
        cfg_p = d / "config.json"
        if not cfg_p.is_file():
            continue
        try:
            raw = json.loads(cfg_p.read_text(encoding="utf-8"))
            tc = raw.get("text_config") or raw
            v = int(tc.get("vocab_size") or 0)
            h = int(tc.get("hidden_size") or 0)
            nl = int(tc.get("num_hidden_layers") or 0)
            if v != target_vocab or h <= 0 or nl <= 0:
                continue
            # Must be genuinely smaller than target (<= 1/2 hidden_size or <= 2B class)
            if target_hidden > 0 and h >= target_hidden:
                continue
            score = h * nl
            if best is None or score < best[0]:
                best = (score, str(d))
        except Exception:
            continue
    return best[1] if best is not None else None


def discover_auto_draft_repo(
    model_dir: str,
    repo_id: Optional[str] = None,
    timeout: float = 4.0,
    prefer_mlx: bool = False,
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
    target_hidden = int(tcfg.get("hidden_size") or 0)
    if target_vocab <= 0:
        return None

    env_draft = os.environ.get("SIDECAR_DRAFT_MODEL", "").strip()
    if env_draft:
        if Path(env_draft).is_dir():
            return {"local_dir": env_draft, "vocab_size": target_vocab}
        cand_list = [env_draft]
    else:
        inferred = (repo_id or _infer_repo_from_model_dir(model_dir) or "").strip()
        base_cand = _lookup_curated_draft(inferred, model_dir)
        cand_list = []
        if base_cand and inferred.lower() != base_cand.lower():
            if prefer_mlx and base_cand in CURATED_MLX_DRAFT_MAP:
                cand_list.append(CURATED_MLX_DRAFT_MAP[base_cand])
            cand_list.append(base_cand)

    for cand_repo in cand_list:
        cand_cfg: Optional[dict[str, Any]] = None
        try:
            from huggingface_hub import hf_hub_download

            local_cfg = hf_hub_download(cand_repo, "config.json", local_files_only=True)
            cand_cfg = json.loads(Path(local_cfg).read_text(encoding="utf-8"))
        except Exception:
            cand_cfg = _http_json(f"https://huggingface.co/{cand_repo}/resolve/main/config.json", timeout=timeout)

        if not isinstance(cand_cfg, dict):
            continue
        dcfg = cand_cfg.get("text_config") or cand_cfg
        if int(dcfg.get("vocab_size") or 0) == target_vocab:
            return {"repo_id": cand_repo, "vocab_size": target_vocab}

    # Generic fallback: any smaller local HF-cached model with exact matching vocab_size
    local_hit = _find_cached_vocab_draft(model_dir, target_vocab, target_hidden)
    if local_hit:
        return {"local_dir": local_hit, "vocab_size": target_vocab}
    return None


def download_auto_draft_repo(repo_id: str) -> str:
    """Download only config, tokenizer, and safetensors weights of a verified tiny draft model."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id,
        allow_patterns=["config.json", "generation_config.json", "*.safetensors", "model.safetensors.index.json", "tokenizer*"],
    )
