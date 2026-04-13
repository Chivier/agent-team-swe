#!/usr/bin/env python3

"""Run two-stage API inference for SWE-bench with a planner model and an executor model.

The planner first produces a concise implementation plan for each instance.
The executor then receives the original task plus that plan and generates a patch.
Outputs remain compatible with the SWE-bench evaluation harness.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import requests
from datasets import load_dataset, load_from_disk
from tqdm.auto import tqdm

from swebench.inference.make_datasets.utils import extract_diff
from swebench.inference.run_api import (
    MODEL_LIMITS,
    call_anthropic,
    call_anthropic_v2,
    call_chat,
    claude_tokenize,
    gpt_tokenize,
    parse_model_args,
)

try:
    import openai
except ImportError:
    openai = None

try:
    import tiktoken
except ImportError:
    tiktoken = None

try:
    from anthropic import Anthropic, HUMAN_PROMPT, AI_PROMPT
except ImportError:
    Anthropic = None
    HUMAN_PROMPT = None
    AI_PROMPT = None

from argparse import ArgumentParser

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


PLANNER_SYSTEM_PROMPT = "You are a read-only planning agent for software issue resolution."


EXECUTOR_SYSTEM_PROMPT = "You are an implementation agent that produces minimal unified diff patches."


def build_planner_input(problem_text: str) -> str:
    return (
        f"{PLANNER_SYSTEM_PROMPT}\n"
        "Read the software issue and produce a compact handoff plan for another model that will implement the fix.\n\n"
        "Behavior:\n"
        "- You are in planning mode, not implementation mode.\n"
        "- Reason from the issue text and any repository context already present in the prompt.\n"
        "- Prefer the smallest plausible fix that resolves the issue without broad refactors.\n"
        "- Call out uncertainty explicitly instead of inventing details.\n\n"
        "Requirements:\n"
        "- Do not write a patch.\n"
        "- Do not include chain-of-thought, inner monologue, or long explanations.\n"
        "- Be concrete about likely files, functions, invariants, and failure modes.\n"
        "- Suggest validation steps that the executor can use to sanity-check the change.\n"
        "- Output exactly these sections and nothing else:\n"
        "## Diagnosis\n"
        "## Candidate Files\n"
        "## Edit Plan\n"
        "## Validation\n"
        "## Risks\n\n"
        "Issue:\n"
        f"{problem_text.strip()}\n"
    )


def build_executor_input(problem_text: str, plan_text: str) -> str:
    return (
        f"{EXECUTOR_SYSTEM_PROMPT}\n"
        "Use the issue description and the planner handoff to generate a unified diff patch that fixes the issue.\n\n"
        "Behavior:\n"
        "- Treat the planner output as guidance, not as ground truth.\n"
        "- If part of the plan conflicts with the issue, follow the issue and make the smallest correction needed.\n"
        "- Prefer targeted edits over broad cleanup.\n"
        "- Preserve existing behavior outside the bug fix.\n\n"
        "Requirements:\n"
        "- Output only a patch in unified diff format.\n"
        "- Do not include prose before or after the patch.\n"
        "- Modify only files that are necessary.\n"
        "- Avoid speculative edits, refactors, or formatting-only changes.\n"
        "- Update tests only when they are directly relevant to the fix.\n\n"
        "Issue:\n"
        f"{problem_text.strip()}\n\n"
        "Planner handoff:\n"
        f"{plan_text.strip()}\n"
    )


def model_nickname(model_name_or_path: str) -> str:
    model_path = Path(model_name_or_path)
    if "checkpoint" in model_path.name:
        return model_path.parent.name
    return model_path.name


def split_prompt(prompt: str) -> tuple[str, str]:
    if "\n" in prompt:
        system_prompt, user_prompt = prompt.split("\n", 1)
        return system_prompt.strip(), user_prompt.strip()
    return "", prompt.strip()


def load_split(dataset_name_or_path: str, split: str):
    if Path(dataset_name_or_path).exists():
        dataset = load_from_disk(dataset_name_or_path)
    else:
        dataset = load_dataset(dataset_name_or_path)
    if split not in dataset:
        raise ValueError(f"Invalid split {split} for dataset {dataset_name_or_path}")
    dataset = dataset[split]
    lens = np.array(list(map(len, dataset["text"])))
    return dataset.select(np.argsort(lens))


def load_existing_ids(output_file: Path) -> set[str]:
    existing_ids: set[str] = set()
    if output_file.exists():
        with open(output_file) as f:
            for line in f:
                data = json.loads(line)
                existing_ids.add(data["instance_id"])
    return existing_ids


def make_output_path(
    planner_model_name_or_path: str,
    executor_model_name_or_path: str,
    dataset_name_or_path: str,
    split: str,
    output_dir: str,
    shard_id: int | None,
    num_shards: int | None,
) -> Path:
    planner_nick = model_nickname(planner_model_name_or_path)
    executor_nick = model_nickname(executor_model_name_or_path)
    output_name = (
        f"planner-{planner_nick}__executor-{executor_nick}"
        f"__{dataset_name_or_path.split('/')[-1]}__{split}"
    )
    if shard_id is not None and num_shards is not None:
        output_name += f"__shard-{shard_id}__num_shards-{num_shards}"
    return Path(output_dir, output_name + ".jsonl")


def maybe_enforce_token_limit(
    provider: str,
    model_name_or_path: str,
    prompt: str,
    model_args: dict,
    max_context_tokens: int | None,
) -> bool:
    token_limit = max_context_tokens
    if token_limit is None and model_name_or_path in MODEL_LIMITS:
        token_limit = MODEL_LIMITS[model_name_or_path]
    if token_limit is None:
        return True
    if provider in {"openai", "openai_compatible"}:
        if tiktoken is None:
            return True
        try:
            encoding = tiktoken.encoding_for_model(model_name_or_path)
        except KeyError:
            return True
        return gpt_tokenize(prompt, encoding) <= token_limit
    if provider == "anthropic":
        if Anthropic is None:
            return True
        api_key = os.environ.get(model_args.get("api_key_env", "ANTHROPIC_API_KEY"), None)
        if api_key is None:
            return True
        anthropic = Anthropic(api_key=api_key)
        return claude_tokenize(prompt, anthropic) <= token_limit
    return True


def openai_stage_call(
    model_name_or_path: str,
    prompt: str,
    model_args: dict,
    provider: str,
    base_url: str | None,
    api_key_env: str,
    max_context_tokens: int | None,
):
    if tiktoken is None or openai is None:
        raise ImportError("OpenAI inference requires the optional datasets dependencies.")
    if not maybe_enforce_token_limit(
        provider, model_name_or_path, prompt, model_args, max_context_tokens
    ):
        return None
    openai_key = os.environ.get(api_key_env, "EMPTY")
    openai.api_key = openai_key
    args = dict(model_args)
    use_azure = args.pop("use_azure", False)
    if use_azure:
        openai.api_type = "azure"
        openai.api_base = "https://pnlpopenai3.openai.azure.com/"
        openai.api_version = "2023-05-15"
        temperature = args.pop("temperature", 0.2)
        top_p = args.pop("top_p", 0.95 if temperature > 0 else 1)
        response, _ = call_chat(
            model_name_or_path,
            prompt,
            use_azure,
            temperature,
            top_p,
            **args,
        )
        if response is None:
            return None
        return response.choices[0].message.content

    if provider == "openai":
        base_url = base_url or "https://api.openai.com/v1"
    elif provider == "openai_compatible":
        if base_url is None:
            raise ValueError("openai_compatible provider requires --*_base_url")
    else:
        raise ValueError(f"Unsupported provider for openai_stage_call: {provider}")

    system_prompt, user_prompt = split_prompt(prompt)
    payload = {
        "model": model_name_or_path,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": args.pop("temperature", 0.2),
        "top_p": args.pop("top_p", 0.95),
    }
    payload.update(args)
    response = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={
            "Authorization": f"Bearer {openai_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=600,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def anthropic_stage_call(
    model_name_or_path: str,
    prompt: str,
    model_args: dict,
    api_key_env: str,
    max_context_tokens: int | None,
):
    if Anthropic is None:
        raise ImportError(
            "Anthropic inference requires the optional datasets dependencies."
        )
    api_key = os.environ.get(api_key_env, None)
    if api_key is None:
        raise ValueError(
            f"Must provide an api key. Expected in {api_key_env} environment variable."
        )
    anthropic = Anthropic(api_key=api_key)
    if not maybe_enforce_token_limit(
        "anthropic",
        model_name_or_path,
        prompt,
        {**model_args, "api_key_env": api_key_env},
        max_context_tokens,
    ):
        return None
    args = dict(model_args)
    temperature = args.pop("temperature", 0.2)
    top_p = args.pop("top_p", 0.95 if temperature > 0 else 1)
    if "claude-3" in model_name_or_path.lower():
        response, _ = call_anthropic_v2(
            prompt, anthropic, model_name_or_path, temperature, top_p, **args
        )
        if response is None:
            return None
        return response.content[0].text
    wrapped_prompt = f"{HUMAN_PROMPT} {prompt}\n\n{AI_PROMPT}"
    response, _ = call_anthropic(
        wrapped_prompt, anthropic, model_name_or_path, temperature, top_p, **args
    )
    if response is None:
        return None
    return response.completion


def infer_provider(model_name_or_path: str, provider: str, base_url: str | None) -> str:
    if provider != "auto":
        return provider
    if model_name_or_path.startswith("claude"):
        return "anthropic"
    if model_name_or_path.startswith("gpt"):
        return "openai"
    if base_url is not None:
        return "openai_compatible"
    raise ValueError(
        f"Could not infer provider for model {model_name_or_path}. "
        "Pass --planner_provider/--executor_provider explicitly."
    )


def generate_text(
    model_name_or_path: str,
    prompt: str,
    model_args: dict,
    provider: str,
    base_url: str | None,
    api_key_env: str,
    max_context_tokens: int | None,
):
    if provider in {"openai", "openai_compatible"}:
        return openai_stage_call(
            model_name_or_path,
            prompt,
            model_args,
            provider,
            base_url,
            api_key_env,
            max_context_tokens,
        )
    if provider == "anthropic":
        return anthropic_stage_call(
            model_name_or_path, prompt, model_args, api_key_env, max_context_tokens
        )
    raise ValueError(f"Invalid provider {provider}")


def main(
    dataset_name_or_path,
    split,
    planner_model_name_or_path,
    executor_model_name_or_path,
    shard_id,
    num_shards,
    output_dir,
    planner_model_args,
    executor_model_args,
    planner_provider,
    executor_provider,
    planner_base_url,
    executor_base_url,
    planner_api_key_env,
    executor_api_key_env,
    planner_max_context_tokens,
    executor_max_context_tokens,
):
    if shard_id is None and num_shards is not None:
        logger.warning(
            "Received num_shards=%s but shard_id is None, ignoring", num_shards
        )
    if shard_id is not None and num_shards is None:
        logger.warning(
            "Received shard_id=%s but num_shards is None, ignoring", shard_id
        )

    planner_model_args = parse_model_args(planner_model_args)
    executor_model_args = parse_model_args(executor_model_args)
    planner_provider = infer_provider(
        planner_model_name_or_path, planner_provider, planner_base_url
    )
    executor_provider = infer_provider(
        executor_model_name_or_path, executor_provider, executor_base_url
    )

    output_file = make_output_path(
        planner_model_name_or_path,
        executor_model_name_or_path,
        dataset_name_or_path,
        split,
        output_dir,
        shard_id,
        num_shards,
    )
    logger.info("Will write to %s", output_file)

    existing_ids = load_existing_ids(output_file)
    logger.info("Read %s already completed ids from %s", len(existing_ids), output_file)

    dataset = load_split(dataset_name_or_path, split)
    if len(existing_ids) > 0:
        dataset = dataset.filter(
            lambda x: x["instance_id"] not in existing_ids,
            desc="Filtering out existing ids",
            load_from_cache_file=False,
        )
    if shard_id is not None and num_shards is not None:
        dataset = dataset.shard(num_shards, shard_id, contiguous=True)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "a+") as f:
        for datum in tqdm(
            dataset,
            desc=(
                f"Planner {planner_model_name_or_path} -> "
                f"Executor {executor_model_name_or_path}"
            ),
        ):
            instance_id = datum["instance_id"]
            problem_text = datum["text"]

            planner_input = build_planner_input(problem_text)
            planner_output = generate_text(
                planner_model_name_or_path,
                planner_input,
                planner_model_args,
                planner_provider,
                planner_base_url,
                planner_api_key_env,
                planner_max_context_tokens,
            )
            if planner_output is None:
                logger.warning("Skipping %s because planner output is empty", instance_id)
                continue

            executor_input = build_executor_input(problem_text, planner_output)
            executor_output = generate_text(
                executor_model_name_or_path,
                executor_input,
                executor_model_args,
                executor_provider,
                executor_base_url,
                executor_api_key_env,
                executor_max_context_tokens,
            )
            if executor_output is None:
                logger.warning(
                    "Skipping %s because executor output is empty", instance_id
                )
                continue

            output_dict = {
                "instance_id": instance_id,
                "model_name_or_path": (
                    f"planner:{planner_model_name_or_path}||"
                    f"executor:{executor_model_name_or_path}"
                ),
                "planner_model_name_or_path": planner_model_name_or_path,
                "executor_model_name_or_path": executor_model_name_or_path,
                "planner_provider": planner_provider,
                "executor_provider": executor_provider,
                "planner_input": planner_input,
                "planner_full_output": planner_output,
                "plan": planner_output,
                "executor_input": executor_input,
                "full_output": executor_output,
                "model_patch": extract_diff(executor_output),
                "text": f"{problem_text}\n\n",
            }
            print(json.dumps(output_dict), file=f, flush=True)

    logger.info("Done!")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_name_or_path",
        type=str,
        required=True,
        help="HuggingFace dataset name or local path",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to use",
    )
    parser.add_argument(
        "--planner_model_name_or_path",
        type=str,
        required=True,
        help="Planner API model name.",
    )
    parser.add_argument(
        "--executor_model_name_or_path",
        type=str,
        required=True,
        help="Executor API model name.",
    )
    parser.add_argument(
        "--shard_id",
        type=int,
        default=None,
        help="Shard id to process. If None, process all shards.",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Number of shards. If None, process all shards.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory for the output jsonl file.",
    )
    parser.add_argument(
        "--planner_model_args",
        type=str,
        default=None,
        help="Planner model args as comma-separated key=value pairs.",
    )
    parser.add_argument(
        "--executor_model_args",
        type=str,
        default=None,
        help="Executor model args as comma-separated key=value pairs.",
    )
    parser.add_argument(
        "--planner_provider",
        type=str,
        default="auto",
        choices=["auto", "openai", "openai_compatible", "anthropic"],
        help="Planner provider type.",
    )
    parser.add_argument(
        "--executor_provider",
        type=str,
        default="auto",
        choices=["auto", "openai", "openai_compatible", "anthropic"],
        help="Executor provider type.",
    )
    parser.add_argument(
        "--planner_base_url",
        type=str,
        default=None,
        help="Planner base URL for OpenAI-compatible endpoints such as vLLM.",
    )
    parser.add_argument(
        "--executor_base_url",
        type=str,
        default=None,
        help="Executor base URL for OpenAI-compatible endpoints such as vLLM.",
    )
    parser.add_argument(
        "--planner_api_key_env",
        type=str,
        default="OPENAI_API_KEY",
        help="Environment variable that stores the planner API key.",
    )
    parser.add_argument(
        "--executor_api_key_env",
        type=str,
        default="OPENAI_API_KEY",
        help="Environment variable that stores the executor API key.",
    )
    parser.add_argument(
        "--planner_max_context_tokens",
        type=int,
        default=None,
        help="Optional hard limit for planner prompt tokens.",
    )
    parser.add_argument(
        "--executor_max_context_tokens",
        type=int,
        default=None,
        help="Optional hard limit for executor prompt tokens.",
    )
    args = parser.parse_args()
    main(**vars(args))
