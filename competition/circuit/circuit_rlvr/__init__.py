"""Circuit RLVR: verifiable-reward tasks for constructive circuit synthesis."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from circuit_rlvr.env import CircuitEnv
    from circuit_rlvr.taskset import CircuitTaskset

__all__ = ["CircuitEnv", "CircuitTaskset"]


def __getattr__(name: str):
    if name == "CircuitEnv":
        from circuit_rlvr.env import CircuitEnv

        return CircuitEnv
    if name == "CircuitTaskset":
        from circuit_rlvr.taskset import CircuitTaskset

        return CircuitTaskset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
