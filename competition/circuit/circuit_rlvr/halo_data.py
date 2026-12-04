"""Build Halo SFT and eval datasets from circuit_rlvr tasks.

Writes JSONL rows in Halo's SFT shape: a ``prompt`` column holding the full
conversation. Train and eval come from ``split_specs``, so functionally
identical task variants stay on one side of the split.

Sources:
  reference   the compact constructive network, always correct and free
  openrouter  a teacher model, filtered by the exact grader

Reference rows can be multiplied by permuting hidden units: permuting a layer's
units and the matching columns of the next layer leaves the function unchanged,
so every variant is a distinct, correct solution.

Usage:
  uv run python -m circuit_rlvr.halo_data --source reference --augment 8
  uv run python -m circuit_rlvr.halo_data --source openrouter --model <id>
"""

from __future__ import annotations

import argparse
import json
import os
import random
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from circuit_rlvr.circuits import FAMILIES, make_task, split_specs, task_name
from circuit_rlvr.gold import reference_answer, reference_network
from circuit_rlvr.grading import grade_answer
from qgpu.bench.run import SYSTEM, task_prompt

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def messages_for(spec: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task_prompt(make_task(spec))},
    ]


def permute_network(network: dict, rng: random.Random) -> dict:
    """Reorder hidden units, and the matching next-layer columns, without changing the function."""
    layers = [
        {
            "weight": [row[:] for row in layer["weight"]],
            "bias": list(layer["bias"]),
            "activation": layer["activation"],
        }
        for layer in network["layers"]
    ]
    for index in range(len(layers) - 1):
        count = len(layers[index]["bias"])
        order = list(range(count))
        rng.shuffle(order)
        layers[index]["weight"] = [layers[index]["weight"][i] for i in order]
        layers[index]["bias"] = [layers[index]["bias"][i] for i in order]
        layers[index + 1]["weight"] = [
            [row[i] for i in order] for row in layers[index + 1]["weight"]
        ]
    return {"layers": layers}


def call_openrouter(api_key: str, model: str, messages: list[dict], timeout: int = 180) -> str:
    body = json.dumps(
        {"model": model, "messages": messages, "temperature": 0.7, "max_tokens": 2048}
    ).encode()
    request = urllib.request.Request(
        OPENROUTER_URL,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    return payload["choices"][0]["message"]["content"]


def reference_variant(spec: dict, variant: int) -> str:
    network = reference_network(spec)
    if variant:
        network = permute_network(network, random.Random(f"{task_name(spec)}:{variant}"))
    return "Here is a constructive solution.\n```json\n" + json.dumps(network) + "\n```\n"


def build_row(
    spec: dict, variant: int, source: str, model: str | None, api_key: str | None
) -> dict | None:
    messages = messages_for(spec)
    if source == "reference":
        completion = reference_variant(spec, variant)
    else:
        assert api_key and model
        try:
            completion = call_openrouter(api_key, model, messages)
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as error:
            print(f"skip {task_name(spec)}: {error}", flush=True)
            return None

    report = grade_answer(spec, completion)
    if not report["passed"]:
        print(f"reject {task_name(spec)}: {report['reason']}", flush=True)
        return None

    return {"prompt": messages + [{"role": "assistant", "content": completion}]}


def eval_row(spec: dict) -> dict:
    return {"task": task_name(spec), "spec": spec, "prompt": messages_for(spec)}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", default=list(FAMILIES))
    parser.add_argument("--max-domain", type=int, default=4096)
    parser.add_argument("--source", choices=["reference", "openrouter"], default="reference")
    parser.add_argument("--model", default="")
    parser.add_argument("--augment", type=int, default=1, help="samples or permutations per task")
    parser.add_argument("--limit", type=int, default=0, help="cap training tasks; 0 means all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--train-out", type=Path, default=Path("data/halo/train.jsonl"))
    parser.add_argument("--eval-out", type=Path, default=Path("data/halo/eval.jsonl"))
    args = parser.parse_args(argv)

    if args.augment < 1:
        parser.error("--augment must be at least 1")
    api_key = os.environ.get("OPENROUTER_API_KEY") if args.source == "openrouter" else None
    if args.source == "openrouter" and not api_key:
        parser.error("OPENROUTER_API_KEY is not set")

    tagged = split_specs(args.families, args.max_domain)
    train = [spec for spec, is_validation in tagged if not is_validation]
    evaluation = [spec for spec, is_validation in tagged if is_validation]
    if args.limit:
        train = train[: args.limit]
    jobs = [(spec, variant) for spec in train for variant in range(args.augment)]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = [
            row
            for row in pool.map(
                lambda job: build_row(job[0], job[1], args.source, args.model, api_key), jobs
            )
            if row is not None
        ]

    write_jsonl(args.train_out, rows)
    write_jsonl(args.eval_out, [eval_row(spec) for spec in evaluation])
    print(
        f"train {len(rows)}/{len(jobs)} rows -> {args.train_out}; "
        f"eval {len(evaluation)} rows -> {args.eval_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
