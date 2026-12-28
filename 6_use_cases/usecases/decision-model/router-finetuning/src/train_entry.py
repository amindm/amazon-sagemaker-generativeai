#!/usr/bin/env python
"""Per-step entry shim — run ONLY the fine-tune step as its own SageMaker job.

SageMaker's entry_script must be a .py; this execs train.sh, which reads its config from
the environment variables the notebook set via environment={...}. The combined pipeline
uses entrypoint.py instead.
"""
import os

here = os.path.dirname(os.path.abspath(__file__))
os.execvp("bash", ["bash", os.path.join(here, "train.sh")])
