# Circuit RLVR — post-training Qwen3-4B to construct exact ReLU circuits

**Track:** `ft-hf` · **Partner track:** `modal` · **Team lead:** @githubpradeep

**Final code branch:** `work` in <https://github.com/githubpradeep/halo>.

## What the model does

The model is given a Boolean or arithmetic function over a finite input domain and
must return one JSON network of ReLU layers that computes it exactly:

```json
{"layers": [
  {"weight": [[1, -1], [0, 1]], "bias": [0, 0], "activation": "relu"},
  {"weight": [[1, 1]], "bias": [0], "activation": "none"}
]}
```

The answer is graded on **every input in the domain**, and every output must be within
tolerance. There is no judge model: the reward is the function itself.

## Method

- **Task space.** 135 distinct functions across ten families (`parity`, `majority`,
  `add`, `mul`, `mod`, `sort`, `max`, `absdiff`, `door`, `battery`), enumerated by
  `circuit_rlvr.circuits.all_specs` and split by `split_specs`, which keeps functionally
  identical variants on one side. The eval set is 34 tasks that share no function with
  training.
- **Data.** Each task has a compact constructive reference network. Permuting a layer's
  hidden units and the matching columns of the next layer leaves the function unchanged,
  so 16 permutations per task give 2,160 distinct, exactly correct targets. Every row is
  filtered through the grader before it is written.
- **Training.** LoRA SFT of Qwen3-4B-Instruct-2507, r=64, alpha=128, on all seven
  projection modules, 4 epochs, one B200. Final training loss 0.057.
- **Evaluation.** `circuit_rlvr.halo_eval` generates in batches and grades each answer
  with the same exact grader used to build the data.

## Results

Held-out split, greedy decoding, seed 0:

| Model | pass@1 | valid response | mean case accuracy |
|---|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | 0.000 | 0.235 | 0.034 |
| submitted adapter | **0.676** | **0.882** | **0.700** |

The adapter solves all `majority` sizes, all `sort`-2 sizes, all `max` and `absdiff`
sizes, and several `mod` sizes exactly. It still fails on 4-bit addition, 3-bit
multiplication, most `mod` sizes above 5 bits, sorting 3–4 items, `door` and `battery`.

## Reproduce

Training, from the repo root inside the Halo 1.3.0 image on one B200:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py competition/configs/qwen3-4b-circuit.yaml
```

Evaluation of the base model and the adapter:

```bash
PYTHONPATH=competition/circuit python -m circuit_rlvr.halo_eval \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --eval-file competition/circuit/eval.jsonl --seed 0

PYTHONPATH=competition/circuit python -m circuit_rlvr.halo_eval \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter pradeepbord/qwen3-4b-circuit-rlvr \
  --eval-file competition/circuit/eval.jsonl --seed 0
```

## Artifacts

- Model: <https://huggingface.co/pradeepbord/qwen3-4b-circuit-rlvr>
- Dataset (2,160 train / 34 eval rows): <https://huggingface.co/datasets/pradeepbord/circuit-rlvr-halo>
- Recipe: `competition/configs/qwen3-4b-circuit.yaml`
- Generator: `competition/circuit/circuit_rlvr/halo_data.py`
- Grader and eval: `competition/circuit/circuit_rlvr/{grading,halo_eval}.py`

## Platforms used

**Modal.** All training and evaluation ran on one B200 through the Halo 1.3.0 Modal
image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) and a `halo-runs` Volume for
the dataset, HF cache and checkpoints. The training job and each evaluation job are in
`competition/modal/`.

## Third-party materials

The task definitions and the constructive reference networks come from the
`circuit-rlvr` project. Halo 1.3.0 and its Qwen3 recipes are the White Circle
competition framework. No other model's outputs were used as training targets.

## Limitations

The remaining failures are capability limits of the 4B base rather than formatting: most
produce a parseable network that is simply wrong. A larger base or RL on the verifier
would be the next step. Evaluation is greedy and single-seed per run; the judges' three
seeds may move the number by a point or two.
