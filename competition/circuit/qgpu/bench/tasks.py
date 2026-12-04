"""The held-out problems. A statement is what the model reads; `fn` is never shown to it.

Every input is an integer in a stated range, and every output is an integer. The domain
is small enough to try in full, so a pass means the network is right everywhere.
"""

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

POINTS = {"easy": 1, "medium": 2, "hard": 3, "expert": 5}


@dataclass(frozen=True)
class Task:
    name: str
    level: str  # easy, medium, hard, expert
    statement: str
    inputs: tuple[tuple[str, int, int], ...]  # name, lo, hi (inclusive)
    outputs: tuple[str, ...]
    fn: Callable[..., tuple[int, ...]]

    def domain(self) -> np.ndarray:
        ranges = [range(lo, hi + 1) for _, lo, hi in self.inputs]
        return np.array(list(itertools.product(*ranges)), dtype=np.float64)

    def targets(self, xs: np.ndarray) -> np.ndarray:
        rows = [self.fn(*(int(v) for v in x)) for x in xs]
        return np.array(rows, dtype=np.float64).reshape(len(xs), len(self.outputs))


def _door(state: int, action: int) -> tuple[int]:
    # 0 closed, 1 open, 2 locked; actions 0 open, 1 close, 2 lock, 3 unlock
    moves = {(0, 0): 1, (1, 1): 0, (0, 2): 2, (2, 3): 0}
    return (moves.get((state, action), state),)


def _battery(charge: int, action: int) -> tuple[int, int]:
    if action == 0:
        return (charge - 3, 1) if charge >= 3 else (charge, 0)
    return (min(charge + 2, 7), 0)


def _add3(a2, a1, a0, b2, b1, b0) -> tuple[int, int, int, int]:
    s = (a2 * 4 + a1 * 2 + a0) + (b2 * 4 + b1 * 2 + b0)
    return (s >> 3 & 1, s >> 2 & 1, s >> 1 & 1, s & 1)


def _bits(value: int, n: int) -> tuple[int, ...]:
    return tuple(value >> k & 1 for k in reversed(range(n)))


def _number(bits) -> int:
    v = 0
    for b in bits:
        v = 2 * v + b
    return v


def _add6(*bits) -> tuple[int, ...]:
    return _bits(_number(bits[:6]) + _number(bits[6:]), 7)


def _door_run(*actions) -> tuple[int]:
    state = 0
    for a in actions:
        (state,) = _door(state, a)
    return (state,)


def _battery_run(*actions) -> tuple[int, int]:
    charge, uses = 4, 0
    for a in actions:
        charge, ran = _battery(charge, a)
        uses += ran
    return (charge, uses)


def _named(prefix: str, n: int) -> tuple[tuple[str, int, int], ...]:
    return tuple((f"{prefix}{k}", 0, 1) for k in reversed(range(n)))


TASKS: dict[str, Task] = {t.name: t for t in [
    Task("xor", "easy",
         "Output 1 when exactly one of a and b is 1, otherwise 0.",
         (("a", 0, 1), ("b", 0, 1)), ("y",),
         lambda a, b: (a ^ b,)),
    Task("majority3", "easy",
         "Output 1 when at least two of a, b, c are 1, otherwise 0.",
         (("a", 0, 1), ("b", 0, 1), ("c", 0, 1)), ("y",),
         lambda a, b, c: (int(a + b + c >= 2),)),
    Task("max2", "easy",
         "Output the larger of a and b.",
         (("a", 0, 7), ("b", 0, 7)), ("y",),
         lambda a, b: (max(a, b),)),
    Task("absdiff", "medium",
         "Output the absolute difference |a - b|.",
         (("a", 0, 7), ("b", 0, 7)), ("y",),
         lambda a, b: (abs(a - b),)),
    Task("compare", "medium",
         "Output three flags: lt is 1 when a < b, eq is 1 when a == b, gt is 1 when a > b. "
         "Exactly one flag is 1.",
         (("a", 0, 7), ("b", 0, 7)), ("lt", "eq", "gt"),
         lambda a, b: (int(a < b), int(a == b), int(a > b))),
    Task("parity4", "medium",
         "Output 1 when an odd number of a, b, c, d are 1, otherwise 0.",
         (("a", 0, 1), ("b", 0, 1), ("c", 0, 1), ("d", 0, 1)), ("y",),
         lambda a, b, c, d: ((a + b + c + d) % 2,)),
    Task("mul2", "medium",
         "Output the product a * b.",
         (("a", 0, 3), ("b", 0, 3)), ("y",),
         lambda a, b: (a * b,)),
    Task("door", "medium",
         "One step of a door. state is 0 closed, 1 open, 2 locked. action is 0 open, "
         "1 close, 2 lock, 3 unlock. open turns closed into open. close turns open into "
         "closed. lock turns closed into locked. unlock turns locked into closed. Any other "
         "pair leaves the state as it was. Output the next state.",
         (("state", 0, 2), ("action", 0, 3)), ("next",),
         _door),
    Task("sort3", "hard",
         "Output a, b, c sorted ascending: lo is the smallest, mid the middle, hi the largest.",
         (("a", 0, 3), ("b", 0, 3), ("c", 0, 3)), ("lo", "mid", "hi"),
         lambda a, b, c: tuple(sorted((a, b, c)))),
    Task("battery", "hard",
         "One step of a battery. action 0 is use: when charge is at least 3, charge drops by "
         "3 and ran is 1; otherwise charge stays and ran is 0. action 1 is charge: charge "
         "rises by 2 but never above 7, and ran is 0. Output the next charge and ran.",
         (("charge", 0, 7), ("action", 0, 1)), ("charge", "ran"),
         _battery),
    Task("add3", "hard",
         "a2 a1 a0 and b2 b1 b0 are two 3-bit numbers, most significant bit first. Output "
         "their sum as 4 bits s3 s2 s1 s0, most significant bit first.",
         (("a2", 0, 1), ("a1", 0, 1), ("a0", 0, 1), ("b2", 0, 1), ("b1", 0, 1),
          ("b0", 0, 1)), ("s3", "s2", "s1", "s0"),
         _add3),
    Task("parity8", "expert",
         "Output 1 when an odd number of the 8 bits b7 ... b0 are 1, otherwise 0.",
         _named("b", 8), ("y",),
         lambda *b: (sum(b) % 2,)),
    Task("mod5", "expert",
         "b7 ... b0 is an 8-bit number, most significant bit first. Output that number "
         "modulo 5.",
         _named("b", 8), ("y",),
         lambda *b: (_number(b) % 5,)),
    Task("mul4", "expert",
         "Output the product a * b.",
         (("a", 0, 15), ("b", 0, 15)), ("y",),
         lambda a, b: (a * b,)),
    Task("add6", "expert",
         "a5 ... a0 and b5 ... b0 are two 6-bit numbers, most significant bit first. Output "
         "their sum as 7 bits s6 ... s0, most significant bit first.",
         _named("a", 6) + _named("b", 6), tuple(f"s{k}" for k in reversed(range(7))),
         _add6),
    Task("sort4", "expert",
         "Output a, b, c, d sorted ascending as o0 <= o1 <= o2 <= o3.",
         (("a", 0, 7), ("b", 0, 7), ("c", 0, 7), ("d", 0, 7)), ("o0", "o1", "o2", "o3"),
         lambda *v: tuple(sorted(v))),
    Task("door7", "expert",
         "A door starts closed. Seven actions a1 ... a7 are applied in that order, each "
         "0 open, 1 close, 2 lock, 3 unlock. The door is 0 closed, 1 open, or 2 locked. open "
         "turns closed into open. close turns open into closed. lock turns closed into "
         "locked. unlock turns locked into closed. Any other action leaves it as it was. "
         "Output the door's state after all seven.",
         tuple((f"a{k}", 0, 3) for k in range(1, 8)), ("state",),
         _door_run),
    Task("battery10", "expert",
         "A battery starts with charge 4. Ten actions a1 ... a10 are applied in that order. "
         "0 is use: when charge is at least 3, charge drops by 3 and the use counts; "
         "otherwise nothing changes. 1 is charge: charge rises by 2 but never above 7. "
         "Output the final charge and uses, the number of uses that counted.",
         tuple((f"a{k}", 0, 1) for k in range(1, 11)), ("charge", "uses"),
         _battery_run),
]}
