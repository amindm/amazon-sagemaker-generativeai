"""
Minimal Amazon Bedrock chat client (boto3), with two transports behind one interface:

  * Converse API (`bedrock-runtime.converse`) — for any Converse-capable model.
  * OpenAI-compatible Chat Completions (`POST .../openai/v1/chat/completions`, SigV4) — for
    models served only on the OpenAI-compatible route (model ids under the `openai.` namespace).
    Auto-selected by model id; everything else uses Converse.

You choose the models — nothing is hard-coded. Pick any models your account has enabled in
Bedrock; list them and set the ids via environment variables (or the flags):
    aws bedrock list-inference-profiles --region us-east-1
    aws bedrock list-foundation-models  --region us-east-1
    export BEDROCK_GEN_MODEL_ID=<your generation model id>
    export BEDROCK_VERIFY_MODEL_ID=<a stronger model id, used to label/verify>
Enable model access in the Bedrock console first. Use a capable model for the bulk generation
pool and a stronger model as the verifier/judge. Chat Completions uses your AWS credentials
(SigV4) — no separate API key needed.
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
_HTTP_RETRY = (429, 500, 502, 503, 504)


def _is_openai_route(model_id: str) -> bool:
    """True for models served on the OpenAI-compatible Chat Completions endpoint rather than
    Converse. On Bedrock these use the `openai.` model-id namespace."""
    return (model_id or "").lower().startswith("openai.")


def _strip_reasoning(text: str) -> str:
    """Remove reasoning channels some models emit inside the answer text (a `<reasoning>...
    </reasoning>` block in message.content). We want only the final answer so downstream JSON
    parsing isn't polluted."""
    import re

    if not text:
        return text
    cleaned = re.sub(r"<(reasoning|think|thinking)>.*?</\1>", "", text,
                     flags=re.DOTALL | re.IGNORECASE)
    # Truncated/unclosed reasoning: drop from the opening tag onward.
    low = cleaned.lower()
    if "<reasoning>" in low:
        cleaned = cleaned[:low.index("<reasoning>")]
    cleaned = cleaned.strip()
    # If stripping removed everything, fall back to text after the last close tag, else original.
    if not cleaned:
        for tag in ("</reasoning>", "</think>", "</thinking>"):
            idx = text.lower().rfind(tag)
            if idx != -1:
                return text[idx + len(tag):].strip()
        return text.strip()
    return cleaned


class BedrockChat:
    def __init__(self, region: str = DEFAULT_REGION, max_retries: int = 6):
        import boto3

        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.region = region
        self.max_retries = max_retries
        self._no_temp = set()  # model ids that rejected `temperature` (reasoning models)

    # ---- Converse transport (default) -----------------------------------------------------
    def _invoke(self, model_id: str, system: str, user: str,
                temperature: float, max_tokens: int) -> dict:
        """One Converse call with retry/backoff. Returns the raw response dict."""
        from botocore.exceptions import ClientError

        inf_cfg = {"maxTokens": max_tokens}
        if model_id not in self._no_temp:
            inf_cfg["temperature"] = temperature
        kwargs = {
            "modelId": model_id,
            "messages": [{"role": "user", "content": [{"text": user}]}],
            "inferenceConfig": inf_cfg,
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
                msg = e.response.get("Error", {}).get("Message", "")
                last_exc = e
                # Some reasoning models reject `temperature`; drop it and retry.
                if code == "ValidationException" and "temperature" in msg.lower() \
                        and "temperature" in inf_cfg:
                    inf_cfg.pop("temperature", None)
                    self._no_temp.add(model_id)
                    LOG.info("model %s rejects temperature; retrying without it", model_id)
                    continue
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

    # ---- OpenAI-compatible Chat Completions transport --------------------------------------
    def _invoke_chat(self, model_id: str, system: str, user: str,
                     temperature: float, max_tokens: int) -> dict:
        """One Chat Completions call over the OpenAI-compatible bedrock-runtime endpoint,
        signed with SigV4. Returns a normalized {text, input_tokens, output_tokens}."""
        import json
        import urllib.error
        import urllib.request

        import boto3
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        url = f"https://bedrock-runtime.{self.region}.amazonaws.com/openai/v1/chat/completions"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        # Reasoning models spend part of the output budget on hidden reasoning, so a small
        # max_tokens can starve the visible answer. Keep a generous floor (AWS guidance for
        # such models is >= 8192) so short-JSON answers still complete.
        out_budget = max(int(max_tokens), 8192)

        sess = boto3.Session()
        creds = sess.get_credentials()
        if creds is None:
            raise SystemExit("No AWS credentials for SigV4 Chat Completions. Configure an IAM "
                             "role or credentials in this environment.")
        creds = creds.get_frozen_credentials()

        delay = 2.0
        last = None
        for attempt in range(self.max_retries):
            send_temp = model_id not in self._no_temp  # reasoning models reject `temperature`
            body_obj = {"model": model_id, "messages": messages, "max_tokens": out_budget}
            if send_temp:
                body_obj["temperature"] = temperature
            payload = json.dumps(body_obj).encode("utf-8")
            aws_req = AWSRequest(method="POST", url=url, data=payload,
                                 headers={"Content-Type": "application/json"})
            SigV4Auth(creds, "bedrock", self.region).add_auth(aws_req)
            req = urllib.request.Request(url, data=payload,
                                         headers=dict(aws_req.headers.items()), method="POST")
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = (data.get("choices") or [{}])[0]
                text = ((choice.get("message") or {}).get("content")) or ""
                usage = data.get("usage", {}) or {}
                return {"text": text,
                        "input_tokens": int(usage.get("prompt_tokens", 0)),
                        "output_tokens": int(usage.get("completion_tokens", 0))}
            except urllib.error.HTTPError as e:
                last = e
                body = e.read().decode("utf-8", "ignore")
                if e.code == 400 and send_temp and "temperature" in body.lower():
                    self._no_temp.add(model_id)
                    LOG.info("model %s rejects temperature; retrying without it", model_id)
                    continue
                if e.code in _HTTP_RETRY and attempt < self.max_retries - 1:
                    LOG.warning("chat.completions HTTP %s (attempt %d/%d); backing off %.1fs",
                                e.code, attempt + 1, self.max_retries, delay)
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise RuntimeError(f"chat.completions HTTP {e.code}: {body[:300]}") from e
            except urllib.error.URLError as e:  # noqa: PERF203
                last = e
                if attempt < self.max_retries - 1:
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise
        raise RuntimeError(f"chat.completions failed after {self.max_retries} retries: {last}")

    # ---- Unified interface ----------------------------------------------------------------
    def _complete(self, model_id: str, system: str, user: str,
                  temperature: float, max_tokens: int) -> dict:
        """Route to the right transport; return {text, input_tokens, output_tokens}."""
        if not model_id:
            raise SystemExit(
                "No Bedrock model id set. Export BEDROCK_GEN_MODEL_ID and "
                "BEDROCK_VERIFY_MODEL_ID (models your account has enabled), or pass "
                "--gen-model / --verify-model / --model explicitly.")
        if _is_openai_route(model_id):
            out = self._invoke_chat(model_id, system, user, temperature, max_tokens)
            out["text"] = _strip_reasoning(out["text"])
            return out
        resp = self._invoke(model_id, system, user, temperature, max_tokens)
        usage = resp.get("usage", {}) or {}
        return {"text": _strip_reasoning(self._text(resp)),
                "input_tokens": int(usage.get("inputTokens", 0)),
                "output_tokens": int(usage.get("outputTokens", 0))}

    def converse(self, model_id: str, system: str, user: str,
                 temperature: float = 0.9, max_tokens: int = 8192) -> str:
        """One request/response, returning the text. Retries on throttling.

        max_tokens is a cap, not a target — non-reasoning models stop early, while reasoning
        reasoning models need the headroom so their hidden reasoning doesn't truncate the
        answer. For the Converse transport the cap is applied as-is; the Chat Completions
        transport also enforces a >= 8192 floor.
        """
        return self._complete(model_id, system, user, temperature, max_tokens)["text"]

    def converse_meta(self, model_id: str, system: str, user: str,
                      temperature: float = 0.0, max_tokens: int = 8192) -> dict:
        """Like converse(), but also returns token usage: {text, input_tokens, output_tokens}."""
        return self._complete(model_id, system, user, temperature, max_tokens)
