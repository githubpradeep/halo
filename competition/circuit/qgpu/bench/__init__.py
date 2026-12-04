"""Circuit bench: a model designs a network for a problem, and every input checks it.

The model chooses the depth, the widths and every weight. The grader runs the network
the model wrote, on the whole input domain, and a task passes only if every output
is the right integer.
"""

from qgpu.bench.net import Network, Rejected, grade, parse
from qgpu.bench.tasks import TASKS, Task

__all__ = ["TASKS", "Network", "Rejected", "Task", "grade", "parse"]
