#!/usr/bin/env python
"""Per-step entry shim — run ONLY the prepare step as its own SageMaker job.

Prepare is CPU-only and normally runs in notebook 01 locally; this shim exists for the
rare case you want it as a separate job. Execs prepare.sh.
"""
import os

here = os.path.dirname(os.path.abspath(__file__))
os.execvp("bash", ["bash", os.path.join(here, "prepare.sh")])
