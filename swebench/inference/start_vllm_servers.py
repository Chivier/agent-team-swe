#!/usr/bin/env python3

"""Start local vLLM servers defined in a planner/executor model registry."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path


def load_models(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    return [model for model in data.get("models", []) if model.get("vllm")]


def main(registry_path: str, logs_dir: str, pid_file: str):
    models = load_models(registry_path)
    logs_dir_path = Path(logs_dir)
    logs_dir_path.mkdir(parents=True, exist_ok=True)
    pid_records = []

    for model in models:
        vllm_cfg = model["vllm"]
        log_path = logs_dir_path / f"{model['id']}.log"
        api_key_env = model.get("api_key_env", "VLLM_API_KEY")
        api_key = os.environ.get(api_key_env, "EMPTY")
        cmd = [
            "vllm",
            "serve",
            vllm_cfg["model"],
            "--host",
            vllm_cfg.get("host", "127.0.0.1"),
            "--port",
            str(vllm_cfg["port"]),
            "--api-key",
            api_key,
        ]
        if vllm_cfg.get("served_model_name"):
            cmd.extend(["--served-model-name", vllm_cfg["served_model_name"]])
        if vllm_cfg.get("tensor_parallel_size") is not None:
            cmd.extend(
                ["--tensor-parallel-size", str(vllm_cfg["tensor_parallel_size"])]
            )
        if vllm_cfg.get("gpu_memory_utilization") is not None:
            cmd.extend(
                [
                    "--gpu-memory-utilization",
                    str(vllm_cfg["gpu_memory_utilization"]),
                ]
            )
        if vllm_cfg.get("max_model_len") is not None:
            cmd.extend(["--max-model-len", str(vllm_cfg["max_model_len"])])
        for extra_arg in vllm_cfg.get("extra_args", []):
            cmd.append(str(extra_arg))

        log_file = open(log_path, "a")
        process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        pid_records.append(
            {
                "id": model["id"],
                "pid": process.pid,
                "log_path": str(log_path),
                "port": vllm_cfg["port"],
            }
        )
        print(
            f"Started {model['id']} on port {vllm_cfg['port']} with pid {process.pid}",
            flush=True,
        )

    with open(pid_file, "w") as f:
        json.dump(pid_records, f, indent=2)
        f.write("\n")
    print(f"Wrote pid records to {pid_file}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registry_path", required=True)
    parser.add_argument("--logs_dir", default="./logs/vllm")
    parser.add_argument("--pid_file", default="./logs/vllm/pids.json")
    args = parser.parse_args()
    main(**vars(args))
