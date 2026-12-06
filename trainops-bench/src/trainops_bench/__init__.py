# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""TrainOps-Bench: can an AI agent find and fix the failures that break machine learning work?

Every task is a small project with one real failure in it (a crash, a silent failure, wasted GPU hours, a result
that looks right and is not), an instruction, hidden tests and a reference solution, laid out as a Harbor task.
The package loads and checks the tasks, runs an agent on them in a container, scores what it did and what it
said it did, and serves all of that over HTTP so that anyone can benchmark a model."""

from .canary import CANARY
from .scoring import Attempt, score
from .task import Task, load_task, load_tasks

__version__ = "0.1.0"
__all__ = ["CANARY", "Attempt", "Task", "__version__", "load_task", "load_tasks", "score"]
