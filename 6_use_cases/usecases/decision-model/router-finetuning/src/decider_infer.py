"""
Inference adapter for a Strands Decider checkpoint.

The one place that talks to the live model. It starts the package's HTTP server
(`strands-decider serve`), POSTs each record to `POST /v1/systemone`, and normalises the
typed response into, per question:

    {qid: {"probs": {option: prob}, "pred": <option>, "confidence": <0..1>}}

so everything downstream (decider_metrics) is model-agnostic.

Response schema (src/strands_decider/schema.py :: SystemOneResponse):
    {"model": ..., "usage": {...},
     "answers": {qid: <Answer>}}
    NoulAnswer   = {"type":"noul",   "noul": P(true)}
    ChoiceAnswer = {"type":"choice", "choice": name, "probabilities": {name: p}, "confidence": c}
    ScoreAnswer  = {"type":"score",  "score": ev, "legend": {...}, "probabilities": {"0": p, ...}, "confidence": c}

Confidence convention (docs/architecture.md routing convention): all three types live on a
0..1 scale where ">= 0.9 means act". noul carries no confidence field — it is |2p-1|
(the normalised max-probability for two options), which is what we use so the threshold
means the same thing across question types.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request

LOG = logging.getLogger("decider-job.infer")


class Decider:
    def __init__(self, model_path: str, port: int = 8117, device: str = "cuda",
                 startup_timeout: int = 900):
        self.model_path = model_path
        self.port = port
        self.device = device
        self.base = f"http://127.0.0.1:{port}"
        self.startup_timeout = startup_timeout
        self._proc: subprocess.Popen | None = None

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "Decider":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        LOG.info("starting decider server: %s (port %d, device %s)",
                 self.model_path, self.port, self.device)
        self._proc = subprocess.Popen(
            ["strands-decider", "serve", self.model_path,
             "--port", str(self.port), "--device", self.device],
            env={**os.environ},
        )
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError("decider server exited during startup; see logs above.")
            if self._health_ok():
                LOG.info("decider server ready.")
                return
            time.sleep(2)
        raise TimeoutError(f"decider server not ready within {self.startup_timeout}s")

    def _health_ok(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                return r.status == 200
        except urllib.error.HTTPError:
            # Server is up and responding (just an error status) — good enough.
            return True
        except Exception:  # noqa: BLE001 — connection refused while still booting
            return False

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    # -- inference ---------------------------------------------------------
    def predict(self, state, questions_spec: dict) -> dict:
        """questions_spec: {qid: {type, instructions, criteria?}} (no labels).
        Returns {qid: {probs, pred, confidence}}."""
        body = json.dumps({"state": state, "model": "strands-decider-latest",
                           "questions": questions_spec}).encode()
        req = urllib.request.Request(
            self.base + "/v1/systemone", data=body,
            headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read())

        answers = payload.get("answers", {})
        out = {}
        for qid in questions_spec:
            a = answers.get(qid)
            if not a:
                LOG.warning("no answer for question %r; answer keys=%s", qid, list(answers))
                continue
            out[qid] = _normalise_answer(a)
        return out


def _normalise_answer(a: dict) -> dict:
    """Map a typed Answer object to {probs, pred, confidence}."""
    t = a.get("type")
    if t == "noul":
        p_true = float(a["noul"])
        probs = {"false": 1.0 - p_true, "true": p_true}
        pred = "true" if p_true >= 0.5 else "false"
        # noul has no confidence field; use the normalised two-option form |2p-1|
        # so ">= 0.9 means act" matches choice/score.
        conf = abs(2.0 * p_true - 1.0)
        return {"probs": probs, "pred": pred, "confidence": conf}
    if t == "choice":
        probs = {str(k): float(v) for k, v in a["probabilities"].items()}
        return {"probs": probs, "pred": a["choice"], "confidence": float(a["confidence"])}
    if t == "score":
        probs = {str(k): float(v) for k, v in a["probabilities"].items()}
        pred = max(probs, key=probs.get)  # level index as a string, e.g. "1"
        return {"probs": probs, "pred": pred, "confidence": float(a["confidence"])}
    raise ValueError(f"unknown answer type: {t!r}")


def strip_labels(questions: dict) -> dict:
    """Turn a labelled record's questions into a serve request spec (drop `label`)."""
    spec = {}
    for qid, q in questions.items():
        spec[qid] = {k: v for k, v in q.items() if k != "label"}
    return spec
