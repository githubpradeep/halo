"""Compact constructive reference networks for model-free task validation."""

import json

from circuit_rlvr.circuits import make_task
from qgpu.bench.tasks import _battery, _door


def var(name: str) -> dict[str, float]:
    return {name: 1.0}


def const(value: float) -> dict[str, float]:
    return {"": float(value)}


def scale(expression: dict[str, float], coefficient: float) -> dict[str, float]:
    return {key: value * coefficient for key, value in expression.items()}


def lin(*expressions: dict[str, float]) -> dict[str, float]:
    out = {}
    for expression in expressions:
        for key, value in expression.items():
            out[key] = out.get(key, 0.0) + value
    return out


class Builder:
    """Build ReLU layers from linear expressions over named units."""

    def __init__(self, inputs) -> None:
        self.names = list(inputs)
        self.layers = []

    def layer(self, units: dict[str, dict[str, float]]) -> None:
        expressions = list(units.values())
        self.layers.append(
            {
                "weight": [
                    [expression.get(name, 0.0) for name in self.names] for expression in expressions
                ],
                "bias": [expression.get("", 0.0) for expression in expressions],
                "activation": "relu",
            }
        )
        self.names = list(units)

    def out(self, expressions: list[dict[str, float]]) -> dict:
        self.layers.append(
            {
                "weight": [
                    [expression.get(name, 0.0) for name in self.names] for expression in expressions
                ],
                "bias": [expression.get("", 0.0) for expression in expressions],
                "activation": "none",
            }
        )
        return {"layers": self.layers}


def digits(builder: Builder, value: dict[str, float], width: int, keep=()) -> list:
    """Extract a nonnegative integer expression as bits, most significant first."""
    bits = []
    for k in reversed(range(width)):
        units = {name: var(name) for name in keep}
        for i, expression in enumerate(bits):
            units[f"bit{i}_{k}"] = expression
        units[f"hi{k}"] = lin(value, const(1 - 2**k))
        units[f"lo{k}"] = lin(value, const(-(2**k)))
        units[f"rest{k}"] = value
        builder.layer(units)
        bits = [var(f"bit{i}_{k}") for i in range(len(bits))]
        bits.append(lin(var(f"hi{k}"), scale(var(f"lo{k}"), -1)))
        value = lin(var(f"rest{k}"), scale(bits[-1], -(2**k)))
    return bits


def _threshold(builder: Builder, value: dict[str, float], threshold: int) -> dict[str, float]:
    builder.layer(
        {
            "at_or_above": lin(value, const(1 - threshold)),
            "strictly_above": lin(value, const(-threshold)),
        }
    )
    return lin(var("at_or_above"), scale(var("strictly_above"), -1))


def _sequence(spec: dict) -> dict:
    """Unroll door or battery dynamics with exact state/action indicators."""
    task = make_task(spec)
    family = spec["family"]
    states, actions = (3, 4) if family == "door" else (8, 2)
    accumulator_size = 0 if family == "door" else 1
    names = [name for name, _, _ in task.inputs]
    builder = Builder(names)
    state = const(0 if family == "door" else 4)
    accumulator = [const(0)] * accumulator_size

    for step, action in enumerate(names):
        rest = names[step + 1 :]
        units = {name: var(name) for name in rest}
        for value in range(states):
            units[f"sp{step}_{value}"] = lin(state, const(-value))
            units[f"sn{step}_{value}"] = lin(scale(state, -1), const(value))
        for value in range(actions):
            units[f"ap{step}_{value}"] = lin(var(action), const(-value))
            units[f"an{step}_{value}"] = lin(scale(var(action), -1), const(value))
        for index in range(accumulator_size):
            units[f"acc{step}_{index}"] = accumulator[index]
        builder.layer(units)

        units = {name: var(name) for name in rest}
        for state_value in range(states):
            for action_value in range(actions):
                units[f"i{step}_{state_value}_{action_value}"] = lin(
                    const(1),
                    scale(var(f"sp{step}_{state_value}"), -1),
                    scale(var(f"sn{step}_{state_value}"), -1),
                    scale(var(f"ap{step}_{action_value}"), -1),
                    scale(var(f"an{step}_{action_value}"), -1),
                )
        for index in range(accumulator_size):
            units[f"keep{step}_{index}"] = var(f"acc{step}_{index}")
        builder.layer(units)

        cells = []
        for state_value in range(states):
            for action_value in range(actions):
                if family == "door":
                    next_state, emitted = _door(state_value, action_value)[0], ()
                else:
                    next_state, ran = _battery(state_value, action_value)
                    emitted = (ran,)
                cells.append((state_value, action_value, next_state, emitted))

        state = lin(
            *[
                scale(var(f"i{step}_{state_value}_{action_value}"), next_state)
                for state_value, action_value, next_state, _ in cells
            ]
        )
        accumulator = [
            lin(
                var(f"keep{step}_{index}"),
                *[
                    scale(var(f"i{step}_{state_value}_{action_value}"), emitted[index])
                    for state_value, action_value, _, emitted in cells
                ],
            )
            for index in range(accumulator_size)
        ]

    return builder.out([state, *accumulator])


def reference_network(spec: dict) -> dict:
    """Return a constructive network using only the task specification."""
    family = spec["family"]
    task = make_task(spec)
    names = [name for name, _, _ in task.inputs]
    builder = Builder(names)

    if family == "parity":
        n = spec["bits"]
        value = {name: 1.0 for name in names}
        return builder.out([digits(builder, value, n.bit_length())[-1]])

    if family == "majority":
        value = {name: 1.0 for name in names}
        return builder.out([_threshold(builder, value, spec["threshold"])])

    if family == "add":
        n = spec["bits"]
        value = {name: float(2 ** int(name[1:])) for name in names}
        return builder.out(digits(builder, value, n + 1))

    if family == "mul":
        n = spec["bits"]
        hi = 2**n - 1
        bits = digits(builder, var("b"), n, keep=["a"])
        builder.layer(
            {
                f"g{index}": lin(var("a"), const(-hi), scale(bit, hi))
                for index, bit in enumerate(bits)
            }
        )
        return builder.out([{f"g{index}": float(2 ** (n - 1 - index)) for index in range(n)}])

    if family == "mod":
        modulus = spec["modulus"]
        value = {name: float(2 ** int(name[1:])) for name in names}
        max_quotient = (2 ** spec["bits"] - 1) // modulus
        units = {"v": value}
        for quotient in range(1, max_quotient + 1):
            units[f"hi{quotient}"] = lin(value, const(1 - modulus * quotient))
            units[f"lo{quotient}"] = lin(value, const(-modulus * quotient))
        builder.layer(units)
        steps = [
            lin(var(f"hi{quotient}"), scale(var(f"lo{quotient}"), -1))
            for quotient in range(1, max_quotient + 1)
        ]
        return builder.out([lin(var("v"), *[scale(step, -modulus) for step in steps])])

    if family == "sort":
        positions = [var(name) for name in names]
        pair_index = 0
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                units = {f"v{pair_index}_{k}": expression for k, expression in enumerate(positions)}
                units[f"d{pair_index}"] = lin(positions[i], scale(positions[j], -1))
                builder.layer(units)
                carried = [var(f"v{pair_index}_{k}") for k in range(len(positions))]
                difference = var(f"d{pair_index}")
                positions = list(carried)
                positions[i] = lin(carried[i], scale(difference, -1))
                positions[j] = lin(carried[j], difference)
                pair_index += 1
        return builder.out(positions)

    if family == "max":
        builder.layer({"difference": lin(var("a"), scale(var("b"), -1)), "b": var("b")})
        return builder.out([lin(var("difference"), var("b"))])

    if family == "absdiff":
        builder.layer(
            {
                "positive": lin(var("a"), scale(var("b"), -1)),
                "negative": lin(var("b"), scale(var("a"), -1)),
            }
        )
        return builder.out([lin(var("positive"), var("negative"))])

    if family in ("door", "battery"):
        return _sequence(spec)

    raise ValueError(f"no reference construction for {family!r}")


def reference_answer(spec: dict) -> str:
    return (
        "Here is a constructive solution.\n```json\n"
        + json.dumps(reference_network(spec))
        + "\n```\n"
    )
