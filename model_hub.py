"""Hugging Face Hub model discovery, metadata inspection, and local cache verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, scan_cache_dir
from huggingface_hub.constants import HF_HUB_CACHE

from config import MODEL_REGISTRY


def search_hf_models(
    pipeline_tag: str,
    search_query: str | None = None,
    limit: int = 5,
    sort_by: str = "downloads",
    api: HfApi | None = None,
) -> pd.DataFrame:
    """Search free `transformers` models on Hugging Face Hub by task and popularity."""
    hf_api = api or HfApi()
    rows: list[dict[str, Any]] = []

    models = hf_api.list_models(
        pipeline_tag=pipeline_tag,
        filter="transformers",
        search=search_query,
        sort=sort_by,
        limit=limit,
    )
    for item in models:
        tags = list(getattr(item, "tags", []) or [])
        license_tags = [t.split("license:", 1)[1] for t in tags if t.startswith("license:")]
        rows.append(
            {
                "model_id": item.id,
                "pipeline_tag": getattr(item, "pipeline_tag", pipeline_tag),
                "downloads": getattr(item, "downloads", 0),
                "likes": getattr(item, "likes", 0),
                "license": license_tags[0] if license_tags else "open-weight",
                "safetensors": "safetensors" in tags,
            }
        )

    return pd.DataFrame(rows)


def inspect_hf_model(model_id: str, api: HfApi | None = None) -> dict[str, Any]:
    """Fetch detailed model metadata and weight size (MB) from Hugging Face Hub."""
    hf_api = api or HfApi()
    info = hf_api.model_info(model_id, files_metadata=True)
    card_data = info.card_data.to_dict() if getattr(info, "card_data", None) else {}

    weight_files = [
        sibling.size
        for sibling in (info.siblings or [])
        if sibling.rfilename in ("model.safetensors", "pytorch_model.bin") and sibling.size
    ]
    weight_mb = round(min(weight_files) / (1024 * 1024), 1) if weight_files else None

    return {
        "model_id": info.id,
        "pipeline_tag": info.pipeline_tag,
        "downloads": info.downloads,
        "likes": info.likes,
        "license": card_data.get("license", "open-source"),
        "language": card_data.get("language", "en"),
        "weight_mb": weight_mb,
        "sha": (info.sha or "")[:10],
    }


def get_model_catalog_dataframe() -> pd.DataFrame:
    """Return a structured summary table of all Hugging Face models used by MyTravelHelper."""
    records = []
    for spec in MODEL_REGISTRY.values():
        records.append(
            {
                "Role": spec["role"],
                "Model Name": spec["model_id"],
                "Task": spec["pipeline_task"],
                "Parameters": spec["parameters"],
                "Size (MB)": spec["size_mb"],
                "Supported Languages": spec["languages"],
                "License": spec["license"],
                "Reasons for Choice": spec["reasons_for_choice"],
            }
        )
    return pd.DataFrame(records)


def get_local_cache_status(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Inspect standard Hugging Face cache status and confirm clean submission folder."""
    cache_path = Path(HF_HUB_CACHE)
    cached_repos: dict[str, float] = {}

    if cache_path.exists():
        try:
            cache_info = scan_cache_dir(cache_path)
            for repo in cache_info.repos:
                cached_repos[repo.repo_id] = round(repo.size_on_disk / (1024 * 1024), 1)
        except Exception:
            cached_repos = {}

    models_status = []
    for key, spec in MODEL_REGISTRY.items():
        mid = spec["model_id"]
        is_cached = mid in cached_repos
        models_status.append(
            {
                "key": key,
                "model_id": mid,
                "task": spec["pipeline_task"],
                "cached_locally": is_cached,
                "disk_mb": cached_repos.get(mid, spec["size_mb"]),
            }
        )

    # Verify no model weight files accidentally reside inside the submission folder
    root = Path(project_dir) if project_dir else Path(__file__).resolve().parent
    weight_exts = {".safetensors", ".bin", ".pt", ".pth", ".onnx"}
    stray_weights = [
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in weight_exts
    ]

    return {
        "hf_cache_dir": str(cache_path),
        "models": models_status,
        "all_cached": all(m["cached_locally"] for m in models_status),
        "submission_folder_clean": len(stray_weights) == 0,
        "stray_weight_files": stray_weights,
    }
