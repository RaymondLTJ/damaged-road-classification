"""Experiment tooling: automated dataset audit, error analysis, taxonomy
evaluation, and the reproducible training runner.

Nothing in this package is imported by the application. It exists so that model
experiments can be planned, executed, and reported from committed inputs while
all bulky artifacts stay out of Git.
"""

from __future__ import annotations
