"""SFT Qwen3-4B on circuit_rlvr tasks through Halo on Modal.

Data lives on the ``halo-runs`` Volume at ``/mnt/halo/data/train.jsonl``; the
checkpoint is written to ``/mnt/halo/checkpoints/qwen3-4b-circuit``.
"""

from pathlib import Path

import modal

app = modal.App("halo-circuit-sft")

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
    timeout=6 * 3600,
)
def train(epochs: float = 3.0, max_length: int = 8192) -> int:
    import os
    import tempfile

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "home"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    # Modal's runtime points TMPDIR and HOME at a read-only mount; whitehalo stages
    # its generated config under TMPDIR, so move both onto the writable Volume
    # before whitehalo is imported.
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    os.environ["TMP"] = "/mnt/halo/tmp"
    os.environ["HOME"] = "/mnt/halo/home"
    os.environ["HALO_SCRATCH"] = "/mnt/halo"
    tempfile.tempdir = "/mnt/halo/tmp"

    import whitehalo as wh

    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        output_dir=Path("/mnt/halo/checkpoints/qwen3-4b-circuit-v5"),
        dataset=("/mnt/halo/data/train.jsonl",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="prompt"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(
                key="lora_target_modules",
                value=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            ),
            wh.ConfigEntry(key="per_device_train_batch_size", value=2),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=8),
            wh.ConfigEntry(key="num_train_epochs", value=epochs),
            wh.ConfigEntry(key="max_length", value=max_length),
            wh.ConfigEntry(key="packing", value=False),
            wh.ConfigEntry(key="learning_rate", value=1e-4),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="save_strategy", value="epoch"),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(epochs: float = 3.0, max_length: int = 8192) -> None:
    rc = train.remote(epochs=epochs, max_length=max_length)
    if rc != 0:
        raise SystemExit(rc)
