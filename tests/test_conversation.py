"""
test_conversation.py — Full test suite for AutoStream AI Agent.

Tests:
  1. Intent detection (all 3 classes)
  2. RAG retrieval accuracy
  3. Lead capture tool (validation & mock function)
  4. Knowledge base integrity
  5. End-to-end multi-turn conversation flow
"""

import pytest
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.intent import detect_intent, get_intent_label
from agent.tools import (
    capture_lead, mock_lead_capture, get_all_leads,
    get_lead_by_email, update_lead_status,
    _is_valid_email, _load_leads, _save_leads,
)
from agent.graph import run_agent, get_last_reply, create_initial_state, retrieve_context


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────
@pytest.fixture(autouse=True)
def isolate_leads(tmp_path, monkeypatch):
    """Redirect lead storage to a temp file for each test."""
    import agent.tools as tools_module
    temp_leads = tmp_path / "leads.json"
    monkeypatch.setattr(tools_module, "LEADS_FILE", str(temp_leads))
    yield


# ─────────────────────────────────────────────
# 1. Intent Detection Tests
# ─────────────────────────────────────────────
class TestIntentDetection:
    """All 3 intent classes must be correctly identified."""

    # Greeting
    def test_greeting_hi(self):
        assert detect_intent("Hi!") == "greeting"

    def test_greeting_hello(self):
        assert detect_intent("Hello, how are you?") == "greeting"

    def test_greeting_hey(self):
        assert detect_intent("Hey there") == "greeting"

    def test_greeting_good_morning(self):
        assert detect_intent("Good morning!") == "greeting"

    # Inquiry
    def test_inquiry_pricing(self):
        assert detect_intent("Tell me about your pricing.") == "inquiry"

    def test_inquiry_plans(self):
        assert detect_intent("What plans do you offer?") == "inquiry"

    def test_inquiry_features(self):
        assert detect_intent("Does the pro plan include AI captions?") == "inquiry"

    def test_inquiry_refund(self):
        assert detect_intent("What is your refund policy?") == "inquiry"

    def test_inquiry_resolution(self):
        assert detect_intent("Do you support 4K resolution?") == "inquiry"

    def test_inquiry_support(self):
        assert detect_intent("Is 24/7 support available?") == "inquiry"

    def test_inquiry_youtube(self):
        assert detect_intent("Does it work for YouTube creators?") == "inquiry"

    # High Intent
    def test_high_intent_want_to_try(self):
        assert detect_intent("I want to try the Pro plan for my YouTube channel.") == "high_intent"

    def test_high_intent_sounds_good(self):
        assert detect_intent("That sounds good, I want to subscribe.") == "high_intent"

    def test_high_intent_sign_up(self):
        assert detect_intent("Sign me up!") == "high_intent"

    def test_high_intent_get_started(self):
        assert detect_intent("I'd like to get started.") == "high_intent"

    def test_high_intent_ready(self):
        assert detect_intent("I'm ready to subscribe.") == "high_intent"

    def test_high_intent_for_channel(self):
        assert detect_intent("I want it for my Instagram page.") == "high_intent"

    # Intent labels
    def test_label_greeting(self):
        assert get_intent_label("greeting") == "Casual Greeting"

    def test_label_inquiry(self):
        assert get_intent_label("inquiry") == "Product / Pricing Inquiry"

    def test_label_high_intent(self):
        assert get_intent_label("high_intent") == "High-Intent Lead (Ready to Sign Up)"


# ─────────────────────────────────────────────
# 2. RAG Retrieval Tests
# ─────────────────────────────────────────────
class TestRAGRetrieval:
    """RAG retrieval must surface correct KB sections."""

    def test_pricing_query_returns_plans(self):
        ctx = retrieve_context("How much does the pro plan cost?")
        assert "AutoStream Plans" in ctx
        assert "$79" in ctx or "79" in ctx

    def test_basic_plan_in_context(self):
        ctx = retrieve_context("Tell me about the basic plan pricing")
        assert "Basic" in ctx
        assert "$29" in ctx or "29" in ctx

    def test_refund_query_returns_policy(self):
        ctx = retrieve_context("What is the refund policy?")
        assert "Refund" in ctx or "refund" in ctx

    def test_support_query_returns_policy(self):
        ctx = retrieve_context("Is 24/7 support available?")
        assert "Support" in ctx or "support" in ctx

    def test_youtube_query_returns_faqs(self):
        ctx = retrieve_context("Does AutoStream work for YouTube?")
        assert "YouTube" in ctx or "FAQ" in ctx

    def test_unknown_query_returns_full_kb(self):
        ctx = retrieve_context("randomxyz123")
        assert "AutoStream" in ctx


# ─────────────────────────────────────────────
# 3. Tool Execution Tests
# ─────────────────────────────────────────────
class TestLeadCapture:
    """mock_lead_capture must only fire when all three fields are valid."""

    def test_mock_lead_capture_prints(self, capsys):
        """Required assignment function must print exact expected string."""
        mock_lead_capture("Jane Doe", "jane@example.com", "YouTube")
        captured = capsys.readouterr()
        assert "Lead captured successfully: Jane Doe, jane@example.com, YouTube" in captured.out

    def test_capture_lead_success(self):
        result = capture_lead("John Smith", "john@test.com", "Instagram")
        assert result is True

    def test_capture_lead_missing_name_fails(self):
        result = capture_lead("", "test@test.com", "TikTok")
        assert result is False

    def test_capture_lead_missing_email_fails(self):
        result = capture_lead("John", "", "YouTube")
        assert result is False

    def test_capture_lead_invalid_email_fails(self):
        result = capture_lead("John", "not-an-email", "YouTube")
        assert result is False

    def test_capture_lead_missing_platform_fails(self):
        result = capture_lead("John", "john@test.com", "")
        assert result is False

    def test_lead_persisted_to_store(self):
        capture_lead("Alice", "alice@test.com", "YouTube")
        lead = get_lead_by_email("alice@test.com")
        assert lead is not None
        assert lead["name"] == "Alice"
        assert lead["platform"] == "YouTube"
        assert lead["status"] == "new"

    def test_duplicate_email_not_duplicated(self):
        capture_lead("Bob", "bob@test.com", "TikTok")
        capture_lead("Bob", "bob@test.com", "TikTok")
        leads = [l for l in get_all_leads() if l["email"] == "bob@test.com"]
        assert len(leads) == 1

    def test_lead_status_update(self):
        capture_lead("Carol", "carol@test.com", "Instagram")
        update_lead_status("carol@test.com", "contacted")
        lead = get_lead_by_email("carol@test.com")
        assert lead["status"] == "contacted"

    def test_email_validation_valid(self):
        assert _is_valid_email("user@example.com") is True
        assert _is_valid_email("user.name+tag@domain.co.uk") is True

    def test_email_validation_invalid(self):
        assert _is_valid_email("notanemail") is False
        assert _is_valid_email("@nodomain.com") is False
        assert _is_valid_email("missing@") is False


# ─────────────────────────────────────────────
# 4. Knowledge Base Integrity Tests
# ─────────────────────────────────────────────
class TestKnowledgeBase:
    KB_PATH = os.path.join(
        os.path.dirname(__file__), "..", "knowledge_base", "autostream_data.json"
    )

    def _load(self) -> dict:
        with open(self.KB_PATH, "r") as f:
            return json.load(f)

    def test_kb_file_exists(self):
        assert os.path.exists(self.KB_PATH)

    def test_kb_valid_json(self):
        data = self._load()
        assert isinstance(data, dict)

    def test_kb_has_two_plans(self):
        data = self._load()
        assert len(data["plans"]) == 2

    def test_basic_plan_price(self):
        data = self._load()
        basic = next(p for p in data["plans"] if p["id"] == "basic")
        assert basic["price_monthly"] == 29

    def test_pro_plan_price(self):
        data = self._load()
        pro = next(p for p in data["plans"] if p["id"] == "pro")
        assert pro["price_monthly"] == 79

    def test_basic_plan_10_videos(self):
        data = self._load()
        basic = next(p for p in data["plans"] if p["id"] == "basic")
        assert basic["videos_per_month"] == 10

    def test_pro_plan_unlimited_videos(self):
        data = self._load()
        pro = next(p for p in data["plans"] if p["id"] == "pro")
        assert pro["videos_per_month"] == "unlimited"

    def test_basic_plan_720p(self):
        data = self._load()
        basic = next(p for p in data["plans"] if p["id"] == "basic")
        assert basic["max_resolution"] == "720p"

    def test_pro_plan_4k(self):
        data = self._load()
        pro = next(p for p in data["plans"] if p["id"] == "pro")
        assert pro["max_resolution"] == "4K"

    def test_pro_plan_ai_captions(self):
        data = self._load()
        pro = next(p for p in data["plans"] if p["id"] == "pro")
        assert pro["ai_captions"] is True

    def test_basic_plan_no_ai_captions(self):
        data = self._load()
        basic = next(p for p in data["plans"] if p["id"] == "basic")
        assert basic["ai_captions"] is False

    def test_refund_policy_7_days(self):
        data = self._load()
        assert data["policies"]["refund_policy"]["refund_window_days"] == 7

    def test_247_support_pro_only(self):
        data = self._load()
        data = self._load()
        support = data["policies"]["support_policy"]["support_247_plans"]
        assert "pro" in support
        assert "basic" not in support


# ─────────────────────────────────────────────
# 5. Conversation Flow Tests (no LLM calls — graph structure only)
# ─────────────────────────────────────────────
class TestConversationState:
    """Test state progression without making real LLM calls."""

    def test_initial_state_is_clean(self):
        state = create_initial_state("test_session")
        assert state["messages"] == []
        assert state["lead_captured"] is False
        assert state["collecting_lead"] is False
        assert state["lead_name"] == ""
        assert state["lead_email"] == ""
        assert state["lead_platform"] == ""

    def test_state_has_session_id(self):
        state = create_initial_state("abc123")
        assert state["session_id"] == "abc123"


# ─────────────────────────────────────────────
# Run directly
# ─────────────────────────────────────────────
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
