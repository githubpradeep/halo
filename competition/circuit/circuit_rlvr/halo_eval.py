"""Score a model on the circuit eval split with exact functional grading.

One command, used for the base model and the tuned model alike:

  python -m circuit_rlvr.halo_eval --model Qwen/Qwen3-4B-Instruct-2507 \
      --eval-file data/halo/eval.jsonl --seed 0

  python -m circuit_rlvr.halo_eval --model Qwen/Qwen3-4B-Instruct-2507 \
      --adapter checkpoints/qwen3-4b-circuit --eval-file data/halo/eval.jsonl --seed 0

Generates in batches and writes the summary after every batch, so a cancelled
run still leaves usable results. Requires a CUDA GPU and transformers.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from circuit_rlvr.grading import grade_answer


def read_rows(path: Path, limit: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def summarise(model: str, adapter: str, seed: int, results: list[dict], total: int) -> dict:
    done = len(results)
    return {
        "model": model,
        "adapter": adapter or None,
        "seed": seed,
        "n": total,
        "scored": done,
        "complete": done == total,
        "pass_at_1": sum(r["passed"] for r in results) / done if done else 0.0,
        "valid_rate": sum(r["valid"] for r in results) / done if done else 0.0,
        "mean_case_accuracy": sum(r["case_accuracy"] for r in results) / done if done else 0.0,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--eval-file", type=Path, default=Path("data/halo/eval.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = read_rows(args.eval_file, args.limit)
    results: list[dict] = []
    if args.out and args.out.is_file():
        try:
            results = json.loads(args.out.read_text()).get("results", [])
        except (json.JSONDecodeError, OSError):
            results = []
    scored = {result["task"] for result in results}
    pending = [row for row in rows if row["task"] not in scored]
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                row["prompt"], tokenize=False, add_generation_prompt=True
            )
            for row in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature or None,
                top_p=0.95 if args.temperature > 0 else None,
            )
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        completions = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for row, completion in zip(batch, completions):
            report = grade_answer(row["spec"], completion)
            results.append(
                {
                    "task": row["task"],
                    "passed": report["passed"],
                    "valid": report["valid"],
                    "case_accuracy": report["case_accuracy"],
                    "reason": report["reason"],
                }
            )
        summary = summarise(args.model, args.adapter, args.seed, results, len(rows))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary))
        print(
            f"batch {start // args.batch_size + 1}: scored {len(results)}/{len(rows)} "
            f"pass@1={summary['pass_at_1']:.3f}",
            flush=True,
        )

    print(json.dumps(summarise(args.model, args.adapter, args.seed, results, len(rows))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
