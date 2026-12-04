"""Serializable procedural circuit tasks used by the RLVR train and validation splits."""

import hashlib
import json
import math

from qgpu.bench.tasks import Task, _battery, _bits, _door, _named, _number

FAMILIES = (
    "parity",
    "majority",
    "add",
    "mul",
    "mod",
    "sort",
    "max",
    "absdiff",
    "door",
    "battery",
)


def task_name(spec: dict) -> str:
    family = spec["family"]
    args = "-".join(f"{key}{value}" for key, value in spec.items() if key != "family")
    return f"{family}-{args}" if args else family


def domain_size(task: Task) -> int:
    return math.prod(hi - lo + 1 for _, lo, hi in task.inputs)


def make_task(spec: dict) -> Task:
    """Rebuild a qgpu Task from its JSON-serializable specification."""
    family = spec["family"]
    name = task_name(spec)

    if family == "parity":
        n = spec["bits"]
        return Task(
            name,
            "medium",
            f"b{n - 1} ... b0 is a {n}-bit string. Output 1 when an odd number of its bits "
            "are 1, otherwise 0.",
            _named("b", n),
            ("y",),
            lambda *bits: (sum(bits) % 2,),
        )

    if family == "majority":
        n, threshold = spec["bits"], spec["threshold"]
        return Task(
            name,
            "medium",
            f"b{n - 1} ... b0 is a {n}-bit string. Output 1 when at least {threshold} of its "
            "bits are 1, otherwise 0.",
            _named("b", n),
            ("y",),
            lambda *bits: (int(sum(bits) >= threshold),),
        )

    if family == "add":
        n = spec["bits"]

        def add(*bits: int) -> tuple[int, ...]:
            return _bits(_number(bits[:n]) + _number(bits[n:]), n + 1)

        return Task(
            name,
            "hard",
            f"a{n - 1} ... a0 and b{n - 1} ... b0 are two {n}-bit numbers, most significant "
            f"bit first. Output their sum as {n + 1} bits, most significant bit first.",
            _named("a", n) + _named("b", n),
            tuple(f"s{k}" for k in reversed(range(n + 1))),
            add,
        )

    if family == "mul":
        n = spec["bits"]
        hi = 2**n - 1
        return Task(
            name,
            "medium",
            "Output the product a * b.",
            (("a", 0, hi), ("b", 0, hi)),
            ("y",),
            lambda a, b: (a * b,),
        )

    if family == "mod":
        n, modulus = spec["bits"], spec["modulus"]

        def mod(*bits: int) -> tuple[int]:
            return (_number(bits) % modulus,)

        return Task(
            name,
            "hard",
            f"b{n - 1} ... b0 is a {n}-bit number, most significant bit first. Output that "
            f"number modulo {modulus}.",
            _named("b", n),
            ("y",),
            mod,
        )

    if family == "sort":
        n, hi = spec["items"], spec["hi"]
        inputs = tuple((f"x{k}", 0, hi) for k in range(n))
        return Task(
            name,
            "hard",
            f"Output x0 ... x{n - 1} sorted ascending as o0 <= o1 <= ... <= o{n - 1}.",
            inputs,
            tuple(f"o{k}" for k in range(n)),
            lambda *values: tuple(sorted(values)),
        )

    if family == "max":
        hi = spec["hi"]
        return Task(
            name,
            "easy",
            "Output the larger of a and b.",
            (("a", 0, hi), ("b", 0, hi)),
            ("y",),
            lambda a, b: (max(a, b),),
        )

    if family == "absdiff":
        hi = spec["hi"]
        return Task(
            name,
            "medium",
            "Output the absolute difference |a - b|.",
            (("a", 0, hi), ("b", 0, hi)),
            ("y",),
            lambda a, b: (abs(a - b),),
        )

    if family == "door":
        n = spec["steps"]

        def door_run(*actions: int) -> tuple[int]:
            state = 0
            for action in actions:
                (state,) = _door(state, action)
            return (state,)

        return Task(
            name,
            "hard",
            f"A door starts closed. {n} actions a1 ... a{n} are applied in that order, each "
            "0 open, 1 close, 2 lock, 3 unlock. Open turns closed into open. Close turns open "
            "into closed. Lock turns closed into locked. Unlock turns locked into closed. Any "
            "other action leaves it as it was. Output the door's final state: 0 closed, 1 open, "
            "or 2 locked.",
            tuple((f"a{k}", 0, 3) for k in range(1, n + 1)),
            ("state",),
            door_run,
        )

    if family == "battery":
        n = spec["steps"]

        def battery_run(*actions: int) -> tuple[int, int]:
            charge, uses = 4, 0
            for action in actions:
                charge, ran = _battery(charge, action)
                uses += ran
            return charge, uses

        return Task(
            name,
            "hard",
            f"A battery starts with charge 4. {n} actions a1 ... a{n} are applied in that "
            "order. 0 is use: when charge is at least 3, charge drops by 3 and the use counts; "
            "otherwise nothing changes. 1 is charge: charge rises by 2 but never above 7. "
            "Output the final charge and uses, the number of uses that counted.",
            tuple((f"a{k}", 0, 1) for k in range(1, n + 1)),
            ("charge", "uses"),
            battery_run,
        )

    raise ValueError(f"unknown circuit family {family!r}; choose from {', '.join(FAMILIES)}")


def all_specs(families: list[str], max_domain: int) -> list[dict]:
    """Enumerate the supported task space, filtered by exhaustive-domain size."""
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise ValueError(f"unknown circuit families: {', '.join(sorted(unknown))}")

    specs = []
    for family in families:
        candidates = []
        if family == "parity":
            candidates = [{"family": family, "bits": n} for n in range(2, 9)]
        elif family == "majority":
            candidates = [
                {"family": family, "bits": n, "threshold": threshold}
                for n in range(3, 9)
                for threshold in range(1, n + 1)
            ]
        elif family in ("add", "mul"):
            candidates = [{"family": family, "bits": n} for n in range(1, 7)]
        elif family == "mod":
            candidates = [
                {"family": family, "bits": n, "modulus": modulus}
                for n in range(2, 9)
                for modulus in range(3, 10)
                if modulus < 2**n
            ]
        elif family == "sort":
            candidates = [
                {"family": family, "items": n, "hi": hi} for n in range(2, 6) for hi in range(1, 16)
            ]
        elif family in ("max", "absdiff"):
            candidates = [{"family": family, "hi": hi} for hi in range(3, 16)]
        elif family == "door":
            candidates = [{"family": family, "steps": n} for n in range(1, 5)]
        elif family == "battery":
            candidates = [{"family": family, "steps": n} for n in range(1, 6)]
        specs.extend(candidates)

    return [spec for spec in specs if domain_size(make_task(spec)) <= max_domain]


def functional_signature(spec: dict) -> str:
    """Identify the complete input/output function, independently of its spec wording."""
    task = make_task(spec)
    xs = task.domain()
    payload = {
        "inputs": task.inputs,
        "outputs": task.outputs,
        "domain": xs.astype(int).tolist(),
        "targets": task.targets(xs).astype(int).tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def split_specs(families: list[str], max_domain: int) -> list[tuple[dict, bool]]:
    """Stratify each family and keep functionally identical variants in one split."""
    by_family = {}
    for spec in all_specs(families, max_domain):
        by_family.setdefault(spec["family"], {}).setdefault(functional_signature(spec), []).append(
            spec
        )

    tagged = []
    for family in FAMILIES:
        if family not in by_family:
            continue
        groups = by_family[family]
        ordered = sorted(groups)
        validation_count = 0
        if len(groups) > 1:
            validation_count = min(len(groups) - 1, max(1, int(len(groups) * 0.2 + 0.5)))
        validation = set(ordered[:validation_count])
        for signature, specs in groups.items():
            for spec in specs:
                tagged.append((spec, signature in validation))
    return tagged
