"""
Minimal Amazon Bedrock chat client via the Converse API (boto3).

Bedrock is NOT OpenAI-compatible, so we call `bedrock-runtime.converse` directly. The
Converse API is model-agnostic: the same call works for any Converse-capable model id, so
swapping models is configuration, not code.

You choose the models. Bedrock model ids are cross-region inference profiles; list the ones
your account has enabled and set them via environment variables (or pass the flags):
    aws bedrock list-inference-profiles --region us-east-1
    aws bedrock list-foundation-models  --region us-east-1
    export BEDROCK_GEN_MODEL_ID=<your generation model id>
    export BEDROCK_VERIFY_MODEL_ID=<a stronger model id, used to label/verify>
Enable model access in the Bedrock console first. Use a capable "generation" model for the
bulk pool and a stronger "verification" model as the judge.
"""
from __future__ import annotations

import logging
import os
import time

LOG = logging.getLogger("datagen.bedrock")

# Config comes from the environment (or the --gen-model / --verify-model / --model flags),
# so no model is hard-coded. These are cross-region inference profiles; verify against
# `aws bedrock list-inference-profiles` for your account.
DEFAULT_REGION = os.environ.get("BEDROCK_REGION", "us-east-1")
DEFAULT_GEN_MODEL = os.environ.get("BEDROCK_GEN_MODEL_ID", "")
DEFAULT_VERIFY_MODEL = os.environ.get("BEDROCK_VERIFY_MODEL_ID", "")

_THROTTLE_ERRORS = ("ThrottlingException", "TooManyRequestsException",
                    "ServiceUnavailableException", "ModelTimeoutException",
                    "InternalServerException")


class BedrockChat:
    def __init__(self, region: str = DEFAULT_REGION, max_retries: int = 6):
        import boto3

        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.region = region
        self.max_retries = max_retries

    def _invoke(self, model_id: str, system: str, user: str,
                temperature: float, max_tokens: int) -> dict:
        """One Converse call with retry/backoff. Returns the raw response dict."""
        if not model_id:
            raise SystemExit(
                "No Bedrock model id set. Export BEDROCK_GEN_MODEL_ID and "
                "BEDROCK_VERIFY_MODEL_ID (any Converse-capable models your account has "
                "enabled), or pass --gen-model / --verify-model / --model explicitly.")
        from botocore.exceptions import ClientError

        kwargs = {
            "modelId": model_id,
            "messages": [{"role": "user", "content": [{"text": user}]}],
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
        }
        if system:
            kwargs["system"] = [{"text": system}]

        delay = 2.0
        last_exc = None
        for attempt in range(self.max_retries):
            try:
                return self.client.converse(**kwargs)
            except ClientError as e:  # noqa: PERF203
                code = e.response.get("Error", {}).get("Code", "")
                last_exc = e
                if code in _THROTTLE_ERRORS and attempt < self.max_retries - 1:
                    LOG.warning("bedrock %s (attempt %d/%d); backing off %.1fs",
                                code, attempt + 1, self.max_retries, delay)
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise
        raise RuntimeError(f"bedrock converse failed after {self.max_retries} retries: {last_exc}")

    @staticmethod
    def _text(resp: dict) -> str:
        return "".join(p.get("text", "") for p in resp["output"]["message"]["content"])

    def converse(self, model_id: str, system: str, user: str,
                 temperature: float = 0.9, max_tokens: int = 4096) -> str:
        """One request/response, returning the text. Retries on throttling."""
        return self._text(self._invoke(model_id, system, user, temperature, max_tokens))

    def converse_meta(self, model_id: str, system: str, user: str,
                      temperature: float = 0.0, max_tokens: int = 64) -> dict:
        """Like converse(), but also returns token usage: {text, input_tokens, output_tokens}."""
        resp = self._invoke(model_id, system, user, temperature, max_tokens)
        usage = resp.get("usage", {}) or {}
        return {"text": self._text(resp),
                "input_tokens": int(usage.get("inputTokens", 0)),
                "output_tokens": int(usage.get("outputTokens", 0))}
