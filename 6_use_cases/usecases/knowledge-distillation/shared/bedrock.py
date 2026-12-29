"""Shared Bedrock chat plumbing — model-family call shapes, no config constants.

Recovered from the original monolithic notebook so stages do not each re-implement the
Bedrock InvokeModel call. Approach-independent: given a bedrock-runtime client and a
model id, send a system+user turn and return the text.

- qwen_chat:   Qwen on Bedrock speaks the OpenAI ChatCompletion schema. It still accepts
               temperature (used greedily for teacher traces, higher for need diversity).
               GPT-OSS on Bedrock accepts the same request shape, so it is also the TEACHER
               generation call for openai.gpt-oss-* (its <reasoning> prefix is stripped).
- claude_chat: Sonnet 5 (judge) removed the sampling knobs; depth is set by
               output_config.effort, and adaptive thinking can prepend a thinking block,
               so max_tokens must cover thinking + answer.
- strip_thinking / strip_reasoning: remove reasoning scratchpads — Qwen <think>…</think>,
               GPT-OSS <reasoning>…</reasoning>, and raw Harmony analysis channels — before the
               text is used as a training target or matched by the verdict regex.

The client and model ids are passed in by the caller (config lives in the notebooks).
"""
import json
import re


def make_bedrock_client(session, region, max_pool_connections=64, max_attempts=8):
    from botocore.config import Config
    return session.client(
        "bedrock-runtime", region_name=region,
        config=Config(retries={"max_attempts": max_attempts, "mode": "adaptive"},
                      max_pool_connections=max_pool_connections),
    )


# Model-family reasoning scratchpads. Each is internal reasoning, never the answer:
#   * Qwen3:             <think>...</think>
#   * GPT-OSS (Bedrock): <reasoning>...</reasoning> prefixed to message.content
#   * GPT-OSS (raw Harmony, e.g. a vLLM/LMI endpoint): an `analysis` channel before the `final`
#     channel — "<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>..."
#     or, with special tokens skipped, "analysis...assistantfinal...".
_SCRATCH_TAGS = ("think", "reasoning")
_HARMONY_FINAL_RE = re.compile(r"<\|channel\|>\s*final\s*<\|message\|>", re.IGNORECASE)
_HARMONY_TRAILER_RE = re.compile(r"<\|(?:return|end|call)\|>\s*$", re.IGNORECASE)


def strip_reasoning(text):
    """Remove every known reasoning scratchpad, leaving only the visible answer (whitespace kept).

    Handles a truncated scratchpad too: an opening tag with no close (generation ran out of budget
    while still reasoning) leaves no answer, so it strips to "" — the honest result for the verdict
    parser. Shared by strip_thinking and kd_eval so every stage strips identically."""
    if not text:
        return ""
    # Raw Harmony: keep only what follows the LAST final-channel marker.
    finals = list(_HARMONY_FINAL_RE.finditer(text))
    if finals:
        return _HARMONY_TRAILER_RE.sub("", text[finals[-1].end():])
    if re.match(r"\s*<\|channel\|>\s*analysis", text, re.IGNORECASE):
        return ""                                   # analysis only, never reached `final`
    # Harmony with special tokens skipped: "analysis....assistantfinal<answer>".
    if re.match(r"\s*analysis", text, re.IGNORECASE) and "assistantfinal" in text:
        return text.rsplit("assistantfinal", 1)[1]
    # Harmony generation continues from a prompt ending "<|start|>assistant", so the first generated
    # tokens are "<|channel|>final<|message|>"; with special tokens skipped only the plain word
    # "final" survives, glued to the answer ("finalVerdict: ...", "final<verdict>..."). Drop it only
    # when it is followed by a non-lowercase/non-space char, so a real "final answer ..." is untouched.
    text = re.sub(r"^\s*final(?=[A-Z<*#\-\[{\d\n])", "", text)
    for tag in _SCRATCH_TAGS:
        text = re.sub(rf"<\s*{tag}\s*>.*?<\s*/\s*{tag}\s*>", "", text,
                      flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(rf"^.*?<\s*/\s*{tag}\s*>", "", text, flags=re.DOTALL | re.IGNORECASE)  # missing open tag
        text = re.sub(rf"<\s*{tag}\s*>.*$", "", text, flags=re.DOTALL | re.IGNORECASE)       # truncated, never closed
    return text


def strip_thinking(text):
    """Remove any reasoning scratchpad (Qwen <think>, GPT-OSS <reasoning>, Harmony analysis
    channel) and surrounding whitespace. Name kept for back-compat with existing callers."""
    return strip_reasoning(text).strip()


def qwen_chat(bedrock, model_id, system, user, max_tokens=2000, temperature=0.0):
    """Qwen on Bedrock via the OpenAI ChatCompletion schema. Returns thinking-stripped text."""
    body = {
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    resp = bedrock.invoke_model(modelId=model_id, body=json.dumps(body))
    payload = json.loads(resp["body"].read())
    return strip_thinking(payload["choices"][0]["message"]["content"] or "")


def claude_chat(bedrock, model_id, system, user, max_tokens=2000, effort="medium"):
    """Claude (Sonnet 5) judge helper. No sampling knobs; depth via output_config.effort."""
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "output_config": {"effort": effort},
        "system": system,
        "messages": [{"role": "user", "content": [{"type": "text", "text": user}]}],
    }
    resp = bedrock.invoke_model(modelId=model_id, body=json.dumps(body))
    payload = json.loads(resp["body"].read())
    return "".join(b["text"] for b in payload["content"] if b["type"] == "text")


def gpt_chat(bedrock, model_id, system, user, max_completion_tokens=2000):
    """OpenAI (GPT-x on Bedrock) judge helper. Speaks the OpenAI ChatCompletion schema like
    qwen_chat, but the GPT reasoning models reject `max_tokens` and require
    `max_completion_tokens`, and take no temperature knob. Returns the message content."""
    body = {
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_completion_tokens": max_completion_tokens,
    }
    resp = bedrock.invoke_model(modelId=model_id, body=json.dumps(body))
    payload = json.loads(resp["body"].read())
    return payload["choices"][0]["message"]["content"] or ""


def judge_chat(bedrock, model_id, system, user, **kw):
    """Family-routing judge call: dispatch to the right request schema by model id so the judge
    model is swappable without touching callers. `openai`/`gpt` ids -> gpt_chat (OpenAI schema,
    max_completion_tokens); `anthropic`/`claude` ids -> claude_chat (Anthropic schema, effort);
    otherwise fall back to qwen_chat (OpenAI schema with max_tokens). Lets stage 2 point
    JUDGE/VERDICT_JUDGE at a GPT or Claude model with the same call site."""
    mid = model_id.lower()
    if "openai" in mid or "gpt" in mid:
        return gpt_chat(bedrock, model_id, system, user,
                        max_completion_tokens=kw.get("max_tokens", kw.get("max_completion_tokens", 2000)))
    if "anthropic" in mid or "claude" in mid:
        return claude_chat(bedrock, model_id, system, user,
                           max_tokens=kw.get("max_tokens", 2000), effort=kw.get("effort", "medium"))
    return qwen_chat(bedrock, model_id, system, user,
                     max_tokens=kw.get("max_tokens", 2000), temperature=kw.get("temperature", 0.0))
