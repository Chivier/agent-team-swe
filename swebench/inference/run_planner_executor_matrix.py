#!/usr/bin/env python3

"""Run a full planner/executor model matrix for SWE-bench inference."""

from __future__ import annotations

import json
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path


def load_registry(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    if "models" not in data or not isinstance(data["models"], list):
        raise ValueError("Registry must contain a top-level 'models' list")
    return {model["id"]: model for model in data["models"]}


def serialize_model_args(model_args: dict | None) -> str | None:
    if not model_args:
        return None
    parts = []
    for key, value in model_args.items():
        if isinstance(value, str):
            parts.append(f'{key}="{value}"')
        else:
            parts.append(f"{key}={value}")
    return ",".join(parts)


def add_model_flags(cmd: list[str], prefix: str, model: dict):
    cmd.extend([f"--{prefix}_model_name_or_path", model["model_name_or_path"]])
    cmd.extend([f"--{prefix}_provider", model["provider"]])
    if model.get("base_url"):
        cmd.extend([f"--{prefix}_base_url", model["base_url"]])
    if model.get("api_key_env"):
        cmd.extend([f"--{prefix}_api_key_env", model["api_key_env"]])
    if model.get("max_context_tokens") is not None:
        cmd.extend(
            [f"--{prefix}_max_context_tokens", str(model["max_context_tokens"])]
        )
    model_args = serialize_model_args(model.get("default_model_args"))
    if model_args:
        cmd.extend([f"--{prefix}_model_args", model_args])


def main(
    registry_path: str,
    dataset_name_or_path: str,
    split: str,
    output_dir: str,
    selected_models: str | None,
    include_self_pairs: bool,
    shard_id: int | None,
    num_shards: int | None,
    dry_run: bool,
):
    registry = load_registry(registry_path)
    model_ids = list(registry.keys())
    if selected_models:
        model_ids = [model_id.strip() for model_id in selected_models.split(",")]
    missing = [model_id for model_id in model_ids if model_id not in registry]
    if missing:
        raise ValueError(f"Unknown model ids: {', '.join(missing)}")

    for planner_id in model_ids:
        for executor_id in model_ids:
            if not include_self_pairs and planner_id == executor_id:
                continue
            planner = registry[planner_id]
            executor = registry[executor_id]
            cmd = [
                sys.executable,
                "-m",
                "swebench.inference.run_api_planner_executor",
                "--dataset_name_or_path",
                dataset_name_or_path,
                "--split",
                split,
                "--output_dir",
                output_dir,
            ]
            if shard_id is not None:
                cmd.extend(["--shard_id", str(shard_id)])
            if num_shards is not None:
                cmd.extend(["--num_shards", str(num_shards)])
            add_model_flags(cmd, "planner", planner)
            add_model_flags(cmd, "executor", executor)
            print(" ".join(cmd))
            if not dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registry_path", required=True, help="Model registry JSON path.")
    parser.add_argument("--dataset_name_or_path", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--selected_models",
        default=None,
        help="Comma-separated subset of model ids. Default: all models in registry.",
    )
    parser.add_argument(
        "--include_self_pairs",
        action="store_true",
        default=False,
        help="Include planner==executor pairs. Default false.",
    )
    parser.add_argument("--shard_id", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    main(**vars(args))
