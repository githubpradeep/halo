"""Score the base model and a LoRA adapter on the circuit eval split.

Runs ``circuit_rlvr.halo_eval`` inside the Halo image. The summary is written to
a file on the Volume, so long generations stream to the container log instead of
being captured in a pipe.
"""

import json
from pathlib import Path

import modal

app = modal.App("halo-circuit-eval")
REPO = "/Users/PRADEEP.BORADO/Documents/misc/circuit-bench"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace:/opt/circuit",
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(f"{REPO}/circuit_rlvr", "/opt/circuit/circuit_rlvr")
    .add_local_dir(f"{REPO}/qgpu", "/opt/circuit/qgpu")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _run(model: str, adapter: str, seed: int, max_new_tokens: int) -> dict:
    import subprocess
    import sys

    tag = "base" if not adapter else "tuned-" + "-".join(adapter.strip("/").split("/")[-2:])
    out_path = f"/mnt/halo/tmp/eval-{tag}-seed{seed}.json"
    command = [
        sys.executable,
        "-m",
        "circuit_rlvr.halo_eval",
        "--model",
        model,
        "--eval-file",
        "/mnt/halo/data/eval.jsonl",
        "--seed",
        str(seed),
        "--max-new-tokens",
        str(max_new_tokens),
        "--out",
        out_path,
    ]
    if adapter:
        command += ["--adapter", adapter]
    subprocess.run(command, check=True)
    return json.loads(Path(out_path).read_text())


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def evaluate(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    adapter: str = "/mnt/halo/checkpoints/qwen3-4b-circuit-v4/checkpoint-532",
    seed: int = 0,
    max_new_tokens: int = 2048,
    include_base: bool = False,
) -> dict:
    result = {}
    if include_base:
        result["base"] = _run(model, "", seed, max_new_tokens)
    result["tuned"] = _run(model, adapter, seed, max_new_tokens)
    volume.commit()
    return result


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    adapter: str = "/mnt/halo/checkpoints/qwen3-4b-circuit-v4/checkpoint-532",
    seed: int = 0,
    include_base: bool = False,
) -> None:
    result = evaluate.remote(
        model=model, adapter=adapter, seed=seed, include_base=include_base
    )
    print(json.dumps(result, indent=2))
