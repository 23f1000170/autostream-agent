"""
tools.py — Tool execution layer for AutoStream AI Agent.

Contains:
  - mock_lead_capture()  : Required assignment function (exact signature)
  - capture_lead()       : Wrapper that validates inputs then calls mock_lead_capture()
  - get_all_leads()      : Retrieve all stored leads
  - get_lead_by_email()  : Look up a specific lead

The tool must NOT be triggered prematurely — all three fields (name, email,
platform) must be collected before mock_lead_capture() is called.
"""

import json
import os
import re
import logging
from datetime import datetime, timezone
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LEADS_FILE = os.path.join(os.path.dirname(__file__), "..", "leads.json")

# Supported creator platforms
SUPPORTED_PLATFORMS = [
    "YouTube", "Instagram", "TikTok", "Facebook",
    "Twitter", "X", "LinkedIn", "Twitch", "Snapchat", "Pinterest",
]


# ─────────────────────────────────────────────
# ✅ Required Assignment Function (exact signature)
# ─────────────────────────────────────────────
def mock_lead_capture(name: str, email: str, platform: str) -> None:
    """
    Mock CRM API call — prints confirmation and persists lead to local store.
    This is the exact function required by the assignment spec.

    Args:
        name:     Full name of the prospective customer.
        email:    Email address.
        platform: Creator platform (YouTube, Instagram, TikTok, etc.)
    """
    print(f"Lead captured successfully: {name}, {email}, {platform}")
    logger.info(f"✅ mock_lead_capture called → name={name!r}, email={email!r}, platform={platform!r}")
    _persist_lead(name=name, email=email, platform=platform)


# ─────────────────────────────────────────────
# Agent-Facing Wrapper (called by graph.py)
# ─────────────────────────────────────────────
def capture_lead(name: str, email: str, platform: str) -> bool:
    """
    Validate inputs and call mock_lead_capture() only when all three values
    are present and valid. Returns True on success, False otherwise.

    ⚠️ This function must never be called with missing or empty fields.
    """
    # Validate inputs
    if not name or not name.strip():
        logger.warning("Lead capture aborted: name is missing.")
        return False
    if not email or not _is_valid_email(email):
        logger.warning(f"Lead capture aborted: invalid email → {email!r}")
        return False
    if not platform or not platform.strip():
        logger.warning("Lead capture aborted: platform is missing.")
        return False

    # All fields present — call the required mock function
    mock_lead_capture(
        name=name.strip(),
        email=email.strip().lower(),
        platform=platform.strip(),
    )
    return True


# ─────────────────────────────────────────────
# Lead Store Helpers
# ─────────────────────────────────────────────
def get_all_leads() -> list[dict]:
    """Return all captured leads from the local store."""
    return _load_leads()


def get_lead_by_email(email: str) -> Optional[dict]:
    """Look up a lead by email address (case-insensitive)."""
    return next(
        (l for l in _load_leads() if l["email"] == email.strip().lower()),
        None,
    )


def update_lead_status(email: str, status: str) -> bool:
    """
    Update the status of an existing lead.
    Valid statuses: 'new', 'contacted', 'converted', 'lost'
    """
    leads = _load_leads()
    updated = False
    for lead in leads:
        if lead["email"] == email.strip().lower():
            lead["status"] = status
            lead["updated_at"] = datetime.now(timezone.utc).isoformat()
            updated = True
            break
    if updated:
        _save_leads(leads)
        logger.info(f"Lead status updated: {email} → {status}")
    return updated


# ─────────────────────────────────────────────
# Internal Helpers
# ─────────────────────────────────────────────
def _persist_lead(name: str, email: str, platform: str) -> None:
    """Save lead record to JSON file store (deduplication by email)."""
    leads = _load_leads()
    existing_emails = {l["email"] for l in leads}
    normalized_email = email.strip().lower()

    if normalized_email in existing_emails:
        logger.info(f"Lead already exists for {normalized_email} — skipping duplicate.")
        return

    leads.append({
        "name": name.strip(),
        "email": normalized_email,
        "platform": platform.strip(),
        "status": "new",
        "captured_at": datetime.now(timezone.utc).isoformat(),
    })
    _save_leads(leads)


def _load_leads() -> list[dict]:
    """Load leads from JSON file store."""
    if not os.path.exists(LEADS_FILE):
        return []
    with open(LEADS_FILE, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def _save_leads(leads: list[dict]) -> None:
    """Persist leads list to JSON file store."""
    with open(LEADS_FILE, "w", encoding="utf-8") as f:
        json.dump(leads, f, indent=2, ensure_ascii=False)


def _is_valid_email(email: str) -> bool:
    """Basic email format validation."""
    pattern = r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email.strip()))


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Test valid capture
    result = capture_lead("Jane Doe", "jane@example.com", "YouTube")
    print(f"Capture result: {result}")

    # Test premature call (missing email)
    result2 = capture_lead("John", "", "Instagram")
    print(f"Invalid capture result: {result2}")  # Should be False

    print("\nAll leads:", json.dumps(get_all_leads(), indent=2))
