"""Ask a model for a network per task, grade it on every input, and write the report.

A rejected answer goes back to the model with the reason and a few inputs it got wrong.
The report keeps first-try passes apart from passes after that feedback.
"""

import statistics
import time

from qgpu.bench.models import ModelError
from qgpu.bench.net import LIMITS, TOLERANCE, Rejected, grade, parse
from qgpu.bench.tasks import POINTS, Task

SYSTEM = (
    "You design small neural networks by hand. You choose the number of layers, the width "
    "of each layer, and every weight. You answer with one JSON network in a ```json block."
)

FORMAT = f"""\
Design a neural network that computes the function below exactly.

The network:
- The input is a column vector x of the inputs, in the order listed, as numbers.
- Each layer computes y = activation(W x + b). W is a list of rows, one row per unit of
  the layer, each row as long as the layer's input. b has one number per unit.
- activation is "relu" (max(0, v)) or "none". ReLU is the only nonlinearity.
- The last layer's units are the outputs, in the order listed.
- You choose the depth, the widths and the weights. At most {LIMITS["layers"]} layers,
  {LIMITS["width"]} units in a layer, {LIMITS["params"]} weights and biases in total.

It is checked on every input in the domain. Each output's absolute error must be strictly
less than {TOLERANCE}, or the network fails.

Answer with the network in one block, in this shape (this example is not a solution):
```json
{{"layers": [
  {{"weight": [[1, -1], [0, 1]], "bias": [0, 0], "activation": "relu"}},
  {{"weight": [[1, 1]], "bias": [0], "activation": "none"}}
]}}
```
"""


def task_prompt(task: Task) -> str:
    ins = "\n".join(f"- {name}: an integer from {lo} to {hi}" for name, lo, hi in task.inputs)
    outs = ", ".join(task.outputs)
    return (
        FORMAT + f"\nInputs, in order:\n{ins}\nOutputs, in order: {outs}\n\n"
        f"Function:\n{task.statement}\n"
    )


def feedback(err: Rejected) -> str:
    lines = [f"That network was rejected: {err}"]
    for ex in err.counterexamples:
        lines.append(f"- input {ex['input']}: expected {ex['expected']}, got {ex['got']}")
    lines.append("Write a corrected network in one ```json block.")
    return "\n".join(lines)


def run_task(task: Task, model, attempts: int = 3) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task_prompt(task)},
    ]
    result = {"task": task.name, "level": task.level, "passed": False, "attempts": []}
    for n in range(1, attempts + 1):
        entry = {"attempt": n}
        try:
            reply = model.complete(messages)
        except ModelError as e:
            entry.update(reason="api_error", message=str(e))
            result["attempts"].append(entry)
            break
        entry.update(
            seconds=round(reply.seconds, 2),
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
        )
        try:
            net = parse(reply.text, len(task.inputs), len(task.outputs))
            graded = grade(net, task)
        except Rejected as e:
            entry.update(
                reason=e.reason,
                message=str(e),
                counterexamples=e.counterexamples,
                answer=reply.text,
            )
            result["attempts"].append(entry)
            messages += [
                {"role": "assistant", "content": reply.text},
                {"role": "user", "content": feedback(e)},
            ]
            continue
        entry.update(
            reason="passed",
            layers=len(net.layers),
            widths=net.widths,
            params=net.params,
            worst_error=round(graded.worst_error, 6),
            cases=graded.cases,
            answer=reply.text,
        )
        result["attempts"].append(entry)
        result["passed"] = True
        break
    last = result["attempts"][-1]
    result["first_try"] = result["passed"] and len(result["attempts"]) == 1
    result["reason"] = last["reason"]
    return result


def run(tasks: list[Task], model, attempts: int = 3, progress=None) -> dict:
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    results = []
    for task in tasks:
        res = run_task(task, model, attempts)
        results.append(res)
        if progress:
            progress(res)
    return {
        "model": getattr(model, "name", "model"),
        "started": started,
        "attempts": attempts,
        "tolerance": TOLERANCE,
        "limits": LIMITS,
        "results": results,
        "totals": totals(results),
    }


def totals(results: list[dict]) -> dict:
    n = len(results)
    passed = [r for r in results if r["passed"]]
    reasons: dict[str, int] = {}
    for r in results:
        for a in r["attempts"]:
            if a["reason"] != "passed":
                reasons[a["reason"]] = reasons.get(a["reason"], 0) + 1
    by_level: dict[str, list[int]] = {}
    for r in results:
        got = by_level.setdefault(r["level"], [0, 0])
        got[0] += r["passed"]
        got[1] += 1
    params = [r["attempts"][-1]["params"] for r in passed]
    tokens = sum(a.get("completion_tokens") or 0 for r in results for a in r["attempts"])
    return {
        "tasks": n,
        "first_try": sum(r["first_try"] for r in results),
        "passed": len(passed),
        "score": sum(POINTS[r["level"]] for r in passed),
        "first_try_score": sum(POINTS[r["level"]] for r in results if r["first_try"]),
        "max_score": sum(POINTS[r["level"]] for r in results),
        "by_level": by_level,
        "failures": reasons,
        "median_params": statistics.median(params) if params else None,
        "completion_tokens": tokens,
    }


def summary(report: dict) -> str:
    t = report["totals"]
    lines = [
        f"circuit bench · {report['model']} · {report['started']}",
        (
            f"{'task':<10} {'level':<7} {'result':<11} {'tries':>5} {'layers':>6} "
            f"{'params':>7}  note"
        ),
    ]
    for r in report["results"]:
        last = r["attempts"][-1]
        if r["passed"]:
            note = f"widths {last['widths']}, worst error {last['worst_error']}"
            lines.append(
                f"{r['task']:<10} {r['level']:<7} {'pass':<11} "
                f"{len(r['attempts']):>5} {last['layers']:>6} {last['params']:>7}  "
                f"{note}"
            )
        else:
            note = last.get("message", "")
            if last.get("counterexamples"):
                ex = last["counterexamples"][0]
                note += f"; {ex['input']} wanted {ex['expected']} got {ex['got']}"
            lines.append(
                f"{r['task']:<10} {r['level']:<7} {r['reason']:<11} "
                f"{len(r['attempts']):>5} {'':>6} {'':>7}  {note[:120]}"
            )
    n = t["tasks"] or 1
    lines += [
        "",
        (
            f"first try {t['first_try']}/{t['tasks']} ({100 * t['first_try'] / n:.0f}%)  "
            f"after feedback {t['passed']}/{t['tasks']} ({100 * t['passed'] / n:.0f}%)"
        ),
        f"score {t['score']}/{t['max_score']} (first try {t['first_try_score']}; points "
        + ", ".join(f"{k} {v}" for k, v in POINTS.items())
        + ")",
        "by level: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in t["by_level"].items()),
        "failed attempts: "
        + (", ".join(f"{k} {v}" for k, v in sorted(t["failures"].items())) or "none"),
        (
            f"median params of passing networks: {t['median_params']}  "
            f"completion tokens: {t['completion_tokens']}"
        ),
    ]
    return "\n".join(lines)
