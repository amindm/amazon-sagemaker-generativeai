#!/usr/bin/env python
"""Per-step entry shim — run ONLY the evaluate step as its own SageMaker job.

Execs evaluate.sh, which reads its config from the environment variables the notebook set
via environment={...}. The combined pipeline uses entrypoint.py instead.
"""
import os

here = os.path.dirname(os.path.abspath(__file__))
os.execvp("bash", ["bash", os.path.join(here, "evaluate.sh")])
