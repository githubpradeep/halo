"""A network a model wrote, and whether it computes a task on every input.

A network is a list of dense layers: `y = activation(W x + b)`, W stored as rows (one per
output). The only nonlinearity is ReLU. The model picks how many layers and how wide.
"""

import json
import math
import re
from dataclasses import dataclass, field

import numpy as np

from qgpu.bench.tasks import Task

TOLERANCE = 0.25  # an output passes when it is this close to the right integer
LIMITS = {"layers": 32, "width": 512, "params": 50_000}
ACTIVATIONS = ("relu", "none")


class Rejected(Exception):
    """Why a network did not pass. `reason` is one of the report's failure kinds."""

    def __init__(self, reason: str, message: str, counterexamples=()) -> None:
        super().__init__(message)
        self.reason = reason
        self.counterexamples = list(counterexamples)


@dataclass
class Layer:
    weight: np.ndarray  # (out, in)
    bias: np.ndarray  # (out,)
    activation: str


@dataclass
class Network:
    layers: list[Layer]

    @property
    def widths(self) -> list[int]:
        return [self.layers[0].weight.shape[1]] + [lay.weight.shape[0] for lay in self.layers]

    @property
    def params(self) -> int:
        return sum(lay.weight.size + lay.bias.size for lay in self.layers)

    def __call__(self, xs: np.ndarray) -> np.ndarray:
        h = xs
        for lay in self.layers:
            h = h @ lay.weight.T + lay.bias
            if lay.activation == "relu":
                h = np.maximum(h, 0.0)
        return h


@dataclass
class Graded:
    worst_error: float
    cases: int
    counterexamples: list = field(default_factory=list)


def extract_json(text: str) -> str | None:
    """The last ```json block, or else the outermost braces in the answer."""
    fences = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    for body in reversed(fences):
        if body.strip().startswith("{"):
            return body
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else None


def parse(text: str, n_in: int, n_out: int, limits: dict | None = None) -> Network:
    limits = LIMITS if limits is None else limits
    raw = extract_json(text or "")
    if raw is None:
        raise Rejected("no_network", "the answer has no JSON network")
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError as e:
        raise Rejected("bad_format", f"the JSON does not parse: {e}") from e
    if not isinstance(spec, dict) or not isinstance(spec.get("layers"), list):
        raise Rejected("bad_format", 'the network must be {"layers": [...]}')
    if not spec["layers"]:
        raise Rejected("bad_format", "the network has no layers")
    if len(spec["layers"]) > limits["layers"]:
        raise Rejected("too_big", f"{len(spec['layers'])} layers; at most {limits['layers']}")
    layers, width = [], n_in
    for i, lay in enumerate(spec["layers"]):
        layers.append(_layer(lay, i, width, limits))
        width = layers[-1].weight.shape[0]
    if width != n_out:
        raise Rejected("bad_format", f"the last layer has {width} outputs; the task has {n_out}")
    net = Network(layers)
    if net.params > limits["params"]:
        raise Rejected("too_big", f"{net.params} parameters; at most {limits['params']}")
    return net


def _layer(lay, i: int, n_in: int, limits: dict) -> Layer:
    where = f"layer {i}"
    if not isinstance(lay, dict):
        raise Rejected("bad_format", f"{where} is not an object")
    act = lay.get("activation", "none")
    if act not in ACTIVATIONS:
        raise Rejected("bad_format", f"{where}: activation must be one of {ACTIVATIONS}")
    w, b = lay.get("weight"), lay.get("bias")
    if not isinstance(w, list) or not w or not all(isinstance(r, list) for r in w):
        raise Rejected("bad_format", f"{where}: weight must be a list of rows")
    if len(w) > limits["width"]:
        raise Rejected("too_big", f"{where} has {len(w)} units; at most {limits['width']}")
    if any(len(r) != n_in for r in w):
        raise Rejected("bad_format", f"{where}: every weight row needs {n_in} numbers")
    if b is None:
        b = [0] * len(w)
    if not isinstance(b, list) or len(b) != len(w):
        raise Rejected("bad_format", f"{where}: bias needs {len(w)} numbers")
    values = [v for r in w for v in r] + list(b)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        raise Rejected("bad_format", f"{where}: weights and biases must be numbers")
    if not all(math.isfinite(v) for v in values):
        raise Rejected("not_finite", f"{where} has a weight that is not finite")
    return Layer(np.array(w, dtype=np.float64), np.array(b, dtype=np.float64), act)


def grade(net: Network, task: Task, show: int = 3) -> Graded:
    """Every input in the domain. Raises Rejected("wrong") with the first counterexamples."""
    xs = task.domain()
    want = task.targets(xs)
    got = net(xs)
    if not np.all(np.isfinite(got)):
        raise Rejected("not_finite", "the network produced a value that is not finite")
    err = np.abs(got - want)
    worst = float(err.max())
    bad = np.flatnonzero((err >= TOLERANCE).any(axis=1))
    if bad.size:
        examples = [{
            "input": dict(zip((n for n, _, _ in task.inputs), (int(v) for v in xs[i]))),
            "expected": dict(zip(task.outputs, (int(v) for v in want[i]))),
            "got": dict(zip(task.outputs, (round(float(v), 4) for v in got[i]))),
        } for i in bad[:show]]
        raise Rejected(
            "wrong", f"wrong on {bad.size} of {len(xs)} inputs", examples)
    return Graded(worst, len(xs))
