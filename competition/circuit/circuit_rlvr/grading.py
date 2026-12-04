"""Parse and grade candidate networks while preserving useful rollout diagnostics."""

import numpy as np

from circuit_rlvr.circuits import make_task
from circuit_rlvr.gold import reference_answer
from qgpu.bench.net import TOLERANCE, Rejected, parse


def grade_answer(spec: dict, text: str) -> dict:
    task = make_task(spec)
    try:
        network = parse(text or "", len(task.inputs), len(task.outputs))
    except Rejected as error:
        return {
            "passed": False,
            "valid": False,
            "reason": error.reason,
            "message": str(error),
            "case_accuracy": 0.0,
            "counterexamples": list(error.counterexamples),
        }
    except (ValueError, OverflowError) as error:
        reason = "not_finite" if isinstance(error, OverflowError) else "bad_format"
        return {
            "passed": False,
            "valid": False,
            "reason": reason,
            "message": f"invalid network: {error}",
            "case_accuracy": 0.0,
            "counterexamples": [],
        }

    xs = task.domain()
    report = {
        "valid": True,
        "layers": len(network.layers),
        "params": network.params,
        "cases": len(xs),
    }
    want = task.targets(xs)
    got = network(xs)
    finite = np.isfinite(got).all(axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        error = np.abs(got - want)
    bad = np.flatnonzero((error >= TOLERANCE).any(axis=1) | ~finite)
    examples = []
    if finite.all():
        examples = [
            {
                "input": dict(zip((name for name, _, _ in task.inputs), (int(v) for v in xs[i]))),
                "expected": dict(zip(task.outputs, (int(v) for v in want[i]))),
                "got": dict(zip(task.outputs, (round(float(v), 4) for v in got[i]))),
            }
            for i in bad[:3]
        ]
    passed = bad.size == 0
    nonfinite_count = int((~finite).sum())
    result = report | {
        "passed": passed,
        "reason": "not_finite" if nonfinite_count else ("passed" if passed else "wrong"),
        "message": (
            f"the network produced nonfinite values on {nonfinite_count} of {len(xs)} inputs"
            if nonfinite_count
            else ("passed" if passed else f"wrong on {bad.size} of {len(xs)} inputs")
        ),
        "case_accuracy": 1.0 - float(bad.size) / len(xs),
        "counterexamples": examples,
    }
    if not nonfinite_count:
        result["worst_error"] = float(error.max())
    return result


def feedback(report: dict) -> str:
    lines = [f"That network was rejected: {report['message']}"]
    for example in report["counterexamples"]:
        lines.append(
            f"- input {example['input']}: expected {example['expected']}, got {example['got']}"
        )
    lines.append("Write a corrected network in one ```json block.")
    return "\n".join(lines)


def reference_report(spec: dict) -> dict:
    return grade_answer(spec, reference_answer(spec))
