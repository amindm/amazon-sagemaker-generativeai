"""
Minimal Amazon Bedrock chat client via the Converse API (boto3).

Bedrock is NOT OpenAI-compatible, so we call `bedrock-runtime.converse` directly. The
Converse API is model-agnostic: the same call works for any Claude (or Nova, Llama, …)
model id, so swapping the generator model is a one-line change (`--gen-model` / the
DEFAULT_* constants below).

Model ids on Bedrock are cross-region inference profiles, e.g.
`us.anthropic.claude-sonnet-4-5-20250929-v1:0`. Find the ones your account has enabled:
    aws bedrock list-inference-profiles --region us-east-1
    aws bedrock list-foundation-models  --region us-east-1 --by-provider anthropic
and enable model access in the Bedrock console first.
"""
from __future__ import annotations

import logging
import time

LOG = logging.getLogger("datagen.bedrock")

# Defaults — change here or pass --gen-model / --verify-model. These are cross-region
# inference profiles; verify against `aws bedrock list-inference-profiles` for your account.
DEFAULT_REGION = "us-east-1"
DEFAULT_GEN_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
# Pinned, in-region, ACTIVE Opus (not the legacy 4-1). Swap to us.anthropic.claude-opus-5-5
# for the most capable judge, or any active profile from `aws bedrock list-inference-profiles`.
DEFAULT_VERIFY_MODEL = "us.anthropic.claude-opus-4-5-20251101-v1:0"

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
