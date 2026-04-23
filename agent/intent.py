"""
intent.py — Intent detection for AutoStream AI Agent.

Classifies user messages into exactly three categories as per assignment spec:
  1. greeting     — Casual greeting / small talk
  2. inquiry      — Product or pricing question
  3. high_intent  — User is ready to sign up / try the product
"""

import re
from typing import Literal

# ─────────────────────────────────────────────
# Type alias
# ─────────────────────────────────────────────
Intent = Literal["greeting", "inquiry", "high_intent"]

# ─────────────────────────────────────────────
# Keyword → Intent Patterns
# Priority order: high_intent → inquiry → greeting → unknown (falls back to inquiry)
# ─────────────────────────────────────────────
INTENT_PATTERNS: dict[str, list[str]] = {
    "high_intent": [
        r"\bi('m| am) (ready|interested|in)\b",
        r"\bsign me up\b",
        r"\bi want to (try|subscribe|sign up|start|get|buy|purchase|join)\b",
        r"\bi('d| would) like to (try|subscribe|sign up|start|get|buy)\b",
        r"\blet('s| us) (do|go|start|try)\b",
        r"\bsounds (good|great|perfect|amazing|awesome)\b",
        r"\bi('ll| will) (take|go with|choose|pick|try)\b",
        r"\bready to\b",
        r"\bsign up\b",
        r"\bsubscribe\b",
        r"\bget started\b",
        r"\bcount me in\b",
        r"\bwhere do i (sign|start|begin)\b",
        r"\bhow do i (sign up|subscribe|get started|join)\b",
        r"\bi('m| am) sold\b",
        r"\bthat('s| is) (exactly|just) what i (need|want|was looking for)\b",
        r"\bfor my (youtube|instagram|tiktok|channel|page)\b",
    ],
    "inquiry": [
        r"\bpric(e|es|ing)\b",
        r"\bplan(s)?\b",
        r"\bfeature(s)?\b",
        r"\bcost(s)?\b",
        r"\bhow much\b",
        r"\bwhat (is|are|does|do)\b",
        r"\btell me (about|more)\b",
        r"\bcan (you|it|i)\b",
        r"\bdo you (have|offer|provide|support)\b",
        r"\bdoes (it|autostream)\b",
        r"\brefund\b",
        r"\bpolic(y|ies)\b",
        r"\bsupport\b",
        r"\bresolution\b",
        r"\b4k\b",
        r"\b720p\b",
        r"\bcaption(s)?\b",
        r"\bsubtitle(s)?\b",
        r"\bvideo(s)?\b",
        r"\bunlimited\b",
        r"\bdifference\b",
        r"\bbasic\b",
        r"\bpro\b",
        r"\bcompare\b",
        r"\bwhich plan\b",
        r"\btrial\b",
        r"\bfree\b",
        r"\byoutube\b",
        r"\binstagram\b",
        r"\btiktok\b",
        r"\bplatform\b",
        r"\bexport\b",
        r"\bhow (does|do|can|long|many)\b",
        r"\bexplain\b",
        r"\binfo(rmation)?\b",
        r"\bdetail(s)?\b",
    ],
    "greeting": [
        r"^\s*h(i|ello|ey|owdy)\b",
        r"^\s*good (morning|afternoon|evening|day)\b",
        r"^\s*what('s| is) up\b",
        r"^\s*greetings\b",
        r"^\s*yo\b",
        r"^\s*sup\b",
        r"^\s*hey there\b",
    ],
}


def detect_intent(text: str) -> Intent:
    """
    Classify user message into one of three intents.

    Priority: high_intent > inquiry > greeting > inquiry (default)

    Args:
        text: Raw user message string.

    Returns:
        'greeting' | 'inquiry' | 'high_intent'
    """
    text_lower = text.lower().strip()

    # Check in priority order
    for intent in ("high_intent", "inquiry", "greeting"):
        for pattern in INTENT_PATTERNS[intent]:
            if re.search(pattern, text_lower):
                return intent  # type: ignore[return-value]

    # Default: treat unknown messages as general inquiry
    return "inquiry"


def get_intent_label(intent: Intent) -> str:
    """Return a human-readable label for logging/display purposes."""
    return {
        "greeting": "Casual Greeting",
        "inquiry": "Product / Pricing Inquiry",
        "high_intent": "High-Intent Lead (Ready to Sign Up)",
    }.get(intent, "Product / Pricing Inquiry")


# ─────────────────────────────────────────────
# Quick smoke test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        ("Hi there!", "greeting"),
        ("Hello, how are you?", "greeting"),
        ("Tell me about your pricing.", "inquiry"),
        ("What's the difference between Basic and Pro?", "inquiry"),
        ("Do you support 4K?", "inquiry"),
        ("What's your refund policy?", "inquiry"),
        ("That sounds good, I want to try the Pro plan for my YouTube channel.", "high_intent"),
        ("I'm ready to sign up!", "high_intent"),
        ("Let's do it. Sign me up.", "high_intent"),
        ("I'd like to subscribe to the pro plan.", "high_intent"),
    ]

    print(f"{'Message':<60} {'Expected':<15} {'Got':<15} {'OK?'}")
    print("─" * 100)
    all_pass = True
    for msg, expected in samples:
        got = detect_intent(msg)
        ok = "✅" if got == expected else "❌"
        if got != expected:
            all_pass = False
        print(f"{msg:<60} {expected:<15} {got:<15} {ok}")

    print()
    print("All tests passed!" if all_pass else "Some tests FAILED — check patterns above.")
