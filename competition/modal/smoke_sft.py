"""Smoke test: Qwen3-4B LoRA SFT on one B200 through Halo's Modal image.

Runs the shipped UltraChat example for a few steps to prove the image, the
Volume and the whitehalo launch path work. Not a real training run.
"""

from pathlib import Path

import modal

app = modal.App("halo-smoke-sft")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    timeout=3600,
)
def train_smoke(max_steps: int = 10) -> int:
    import os

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        overrides=[
            wh.override("output_dir", "/mnt/halo/checkpoints/smoke-qwen3-4b"),
            wh.override("report_to", "none"),
            wh.override("max_steps", max_steps),
            wh.override("save_strategy", "no"),
            wh.override("eval_strategy", "no"),
            wh.override("logging_steps", 1),
        ],
    )
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(max_steps: int = 10) -> None:
    rc = train_smoke.remote(max_steps=max_steps)
    if rc != 0:
        raise SystemExit(rc)
