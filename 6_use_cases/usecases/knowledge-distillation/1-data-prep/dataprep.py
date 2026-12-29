"""Stage-1 (data prep) method — building the problem instances.

Stage-1-specific logic that would otherwise clutter the notebook: rendering a
product record into the grounding block, screening out garbled/placeholder
records, and constructing shopper needs (the tension/persona design and the
need-generation prompt/system messages). Generic text/record helpers
(normalize, richness, garbled_ratio, shingle_hash, overlap) live in
shared/seqkd_utils and are imported by the notebook.

The output of stage 1 is prompts.jsonl: one problem instance per line,
  {prompt_messages, target_verdict, meta}
where prompt_messages is the user turn the model will answer and target_verdict
is the INTENDED class used to steer generation (the authoritative
reference_verdict is set by the teacher in stage 2).
"""
import re
from seqkd_utils import garbled_ratio   # shared plumbing


# --------------------------------------------------------------------------- #
# Product rendering + record screening
# --------------------------------------------------------------------------- #
def render_product(r):
    """The grounding block that travels in the prompt."""
    lines = [f"Title: {r['title']}"]
    if r.get("store"):
        lines.append(f"Brand: {r['store']}")
    if r.get("price") not in (None, ""):
        lines.append(f"Price: ${r['price']}")
    if r.get("avg_rating"):
        lines.append(f"Avg rating: {r['avg_rating']} ({r.get('rating_count', '?')} ratings)")
    if r["features"]:
        lines.append("Features:")
        lines += [f"  - {f}" for f in r["features"][:8]]
    if r["details"]:
        lines.append("Specifications:")
        lines += [f"  - {k}: {v}" for k, v in list(r["details"].items())[:20]]
    if r["description"]:
        lines.append("Description: " + r["description"][:800])
    return "\n".join(lines)


def looks_usable(r):
    """A record is usable only if its rendered block is mostly real text, and it
    carries no obviously-bogus spec that would drive a bad calibration call.
    Rejects garbled placeholder records that richness() cannot see through, and
    physically-impossible sound levels (<=2 dB) that are data errors."""
    block = render_product(r)
    if garbled_ratio(block) > 0.15:
        return False
    for k, v in (r.get("details") or {}).items():
        kl, vl = k.lower(), str(v).lower()
        if "db" in kl or "sound" in kl or "noise" in kl:
            m = re.search(r"(\d+(?:\.\d+)?)", vl)
            if m and float(m.group(1)) <= 2:
                return False
    return True


# --------------------------------------------------------------------------- #
# Shopper-need construction (tensions x personas)
# --------------------------------------------------------------------------- #
# Each tension is a pair of goals that PULL AGAINST each other through a shared
# attribute (not a single topic), and names the attributes it turns on so both
# sides stay checkable against stated specs.
TENSIONS = [
    ("capacity vs. footprint", "wants more capacity than the space they describe comfortably "
                               "allows; turns on dimensions against capacity"),
    ("performance vs. electrical limit", "wants strong performance on a circuit or voltage they "
                                         "state; turns on wattage/voltage against output"),
    ("performance vs. noise", "wants powerful operation and quiet operation at once; turns on "
                              "power/CFM/motor against a decibel rating"),
    ("features vs. budget", "wants specific features at a price ceiling they state; turns on "
                            "price against the feature list"),
    ("commercial durability vs. domestic fit", "wants heavy-duty build in a domestic space; turns "
                                               "on weight/size/duty rating against the space"),
    ("efficiency vs. speed", "wants low running cost and fast results; turns on energy rating "
                             "against cycle time or wattage"),
    ("portability vs. capacity", "wants to move or store it easily but hold a lot; turns on "
                                 "weight/dimensions against capacity"),
]

PERSONAS = [
    "a renter in a small apartment",
    "a small cafe owner outfitting a counter",
    "someone setting up a home office",
    "a first-time buyer on a tight budget",
    "a retiree who wants something simple and quiet",
]

# Explicit target-class rotation keeps the verdict prior flat by construction
# rather than hoping the generator stays balanced (an earlier tradeoff-seeking
# version produced ~79% partial_fit). The authoritative verdict is still the
# teacher's (stage 2); this only STEERS generation toward a class.
TARGET_MIX = [
    ("good_fit", "Both constraints are clearly satisfied by attributes stated in the record. "
                 "Still make the shopper state two real constraints."),
    ("partial_fit", "One constraint is satisfied and one is genuinely in tension with a stated "
                    "attribute, or falls on something the record does not state."),
    ("poor_fit", "At least one constraint is clearly contradicted by a stated attribute."),
]

# System prompt for need generation: needs must rank must-have vs nice-to-have
# severity (so the answer can be a decisive good/poor rather than a shrug) and
# must not be answerable by the title/one feature alone.
NEED_SYS = (
    "You write a realistic shopper need for a product-fit question, judgeable from the product "
    "attributes. Real shoppers rank what they want: some things are MUST-HAVES they would refuse "
    "the product over, others are NICE-TO-HAVES they would like but could live without.\n"
    "You will be given a TENSION: two goals that pull against each other. Build the need around it, "
    "but make the SEVERITY explicit in the shopper's own words -- clearly signal which part is a "
    "must-have and which is a preference (e.g. 'I absolutely need X ... and would ideally also Y'). "
    "This ranking is what lets the answer be a decisive good/poor fit rather than a shrug: a product "
    "that nails the must-have but misses the nice-to-have is a GOOD fit, not a maybe.\n"
    "1-2 sentences. Do NOT be answerable by the title or a single feature bullet alone. Describe the "
    "situation in the shopper's terms -- a space, a budget, a household, a usage pattern -- not the "
    "record's vocabulary. Never mention the title, brand, or model. Do not reveal or hint at the "
    "verdict. Return only the shopper text."
)

# Review-derived needs (calibration cases): rewrite a real review into the
# PRE-purchase situation, never leaking how it turned out.
REVIEW_EXTRACT_SYS = (
    "You convert a written product review into the shopping need the reviewer had BEFORE they "
    "bought. Output 2-4 sentences in the shopper's own first person, present tense, describing "
    "their situation and what they need the product to do.\n"
    "Hard rules:\n"
    "- Never reveal how it turned out. No outcome, no satisfaction, no complaint, no failure, no "
    "verdict words, and no past tense about the product itself.\n"
    "- Keep every concrete constraint the reviewer reveals -- the space, the machine it must "
    "match, the volume they handle, their budget. These are what make the need checkable.\n"
    "- Invent nothing the review does not support.\n"
    "- Do not mention the review, the rating, or the product by name.\n"
    "Return only the need text."
)

LEAK_SYS = (
    "Does this shopper need leak how the purchase turned out -- satisfaction, a complaint, a "
    'failure, or a verdict? Return ONLY JSON: {"leaks": true|false, "evidence": "<quote or empty>"}'
)


def need_prompt(r, tension, persona, target=None):
    """User prompt for generating one synthetic shopper need for record r."""
    return need_prompt_from_block(render_product(r), tension, persona, target)


def need_prompt_from_block(product_block, tension, persona, target=None):
    """need_prompt for an already-rendered product block (the demo generates needs for test-set
    products, which exist only as rendered blocks). Single source of truth for the prompt text."""
    axis, how = tension
    aim = ""
    if target:
        label, howv = target
        aim = (f"Design the need so that the honest verdict would be {label}. {howv}\n"
               "Do not state or hint at the verdict in the sentence itself.\n")
    return (
        f"Product attributes:\n{product_block}\n\n"
        f"Shopper persona: {persona}\n"
        f"TENSION to build the need around: {axis} -- the shopper {how}.\n"
        f"{aim}\n"
        "Write one natural shopper sentence stating their situation and what they need, "
        "phrased so it can be judged against the attributes above."
    )


def build_prompt_messages(product_block, need):
    """Assemble the user turn (the problem instance the model answers). This is
    the shared prompt both techniques consume — identical across SeqKD and logit
    KD so they are measured on the same inputs."""
    user = (
        f"Product:\n{product_block}\n\n"
        f"Shopper need: {need}\n\n"
        "Reason step by step over the attributes, then give a verdict of "
        "good_fit, partial_fit, or poor_fit."
    )
    return [{"role": "user", "content": user}]
