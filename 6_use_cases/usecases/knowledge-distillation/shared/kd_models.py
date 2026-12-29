"""Model-family plumbing for the custom stage-5/6 training scripts (logit KD, on-policy KD).

Copied next to each stage's src/ at job-build time is NOT required: the stage notebooks ship this file
inside the training source dir (see kd_common.make_trainer callers), and train.py imports it as a sibling.

Handles the two families the scripts support:
  * qwen3   — bf16 safetensors; LoRA on attention + per-projection MLP modules.
  * gpt-oss — MXFP4 MoE weights. Loaded DEQUANTIZED to bf16 (Mxfp4Config(dequantize=True)) so no
              MXFP4 kernels run (they failed on the p5 host driver at serving time). LoRA targets match
              the managed SFT recipe's adapters (attention projections + the fused expert parameters via
              PEFT `target_parameters`), so the resulting adapter attaches to the shared bf16 endpoint
              exactly like the SFT-labels / SeqKD adapters do.

Chat template: GPT-OSS's Harmony template stamps the CURRENT DATE and a reasoning effort into the
system turn. Offline logit KD aligns precomputed teacher logits to training tokens by position, so the
template must render identically in the precompute job and the training job — CHAT_TEMPLATE_KWARGS pins
both. Qwen templates ignore these variables.
"""
import torch

FIXED_DATE = "2026-11-02"   # pinned so precompute and training tokenize identically


def family(model_id):
    m = (model_id or "").lower()
    if "gpt-oss" in m:
        return "gpt-oss"
    if "qwen3" in m:
        return "qwen3"
    return None


def make_deterministic(tok, model_id):
    """Patch the tokenizer's chat template IN PLACE so it renders identically on any day/machine.

    The Harmony template reads the date only via the `strftime_now("%Y-%m-%d")` global (there is no
    variable to pass), so the call is replaced with a literal. Idempotent; no-op for other families.
    Call once right after AutoTokenizer.from_pretrained in every job that tokenizes training data."""
    if family(model_id) == "gpt-oss" and tok.chat_template:
        tok.chat_template = tok.chat_template.replace('strftime_now("%Y-%m-%d")', f'"{FIXED_DATE}"')
    return tok


def chat_template_kwargs(model_id):
    """Extra apply_chat_template kwargs (Harmony reasoning effort pinned to the served setting)."""
    return {"reasoning_effort": "low"} if family(model_id) == "gpt-oss" else {}


def apply_template(tok, msgs, *, model_id, add_generation_prompt, tokenize=True):
    return tok.apply_chat_template(msgs, add_generation_prompt=add_generation_prompt,
                                   tokenize=tokenize, **chat_template_kwargs(model_id))


def load_kwargs(model_id, dtype=torch.bfloat16):
    """from_pretrained kwargs for this family (dtype + dequantization for GPT-OSS)."""
    kw = {"torch_dtype": dtype, "trust_remote_code": True}
    if family(model_id) == "gpt-oss":
        from transformers import Mxfp4Config
        kw["quantization_config"] = Mxfp4Config(dequantize=True)
    return kw


def lora_config(model_id, r, alpha, dropout=0.05):
    from peft import LoraConfig
    if family(model_id) == "gpt-oss":
        return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                          target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])


def student_device_map(model_id):
    """GPT-OSS-20B (~42GB bf16 + grads/activations) gets its own GPU 0; small Qwen students too.
    The co-resident teacher is placed on the remaining GPUs via teacher_max_memory()."""
    return {"": 0}


def teacher_max_memory(n_gpus, reserve_gpu0=True, per_gpu="130GiB"):
    """Keep GPU 0 for the student when co-resident; spread the teacher across the rest."""
    mm = {i: per_gpu for i in range(n_gpus)}
    if reserve_gpu0 and n_gpus > 1:
        mm[0] = "0GiB"
    return mm


def sparse_moe(model):
    """Force token-routed (sparse) expert compute on a GPT-OSS model in eval mode. Returns the model.

    transformers' GptOssExperts.forward takes the DENSE path (every token through EVERY expert, then
    weighted) whenever the module is not training and not on CPU — meant for small-batch generation.
    For a 128-expert / top-4 teacher that is ~32x the needed expert FLOPs (measured: ~12 s/row live KD on
    p5en). The sparse branch is selected by the experts module's own `training` flag and is
    mathematically identical (non-routed experts get weight 0 in the dense path). Only the experts
    modules' flags are flipped, so dropout/other layers stay in eval. Call AFTER every model.eval().

    NOT USED — MEASURED SLOWER (2026-11-03, GPT-OSS-120B teacher forward on p5en, ~1030-token rows):
    dense 0.72 s/row vs sparse 1.44 s/row. The dense path is one batched bmm; the sparse path is a
    Python loop of small matmuls, and with ~1k tokens nearly every expert is hit. Kept for reference."""
    for m in model.modules():
        if type(m).__name__ == "GptOssExperts":
            m.training = True
    return model
