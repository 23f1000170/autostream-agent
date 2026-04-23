"""
graph.py — Main LangGraph agent for AutoStream AI.

Architecture:
  User message
       │
  [classify_intent]  ──►  greeting | inquiry | high_intent
       │
  ┌────┴────────────────────────────┐
  │                                 │
  ▼                                 ▼
[rag_retrieval]              [collect_or_respond]
(on inquiry)                 (on greeting / high_intent)
  │                                 │
  └──────────────┬──────────────────┘
                 ▼
        [generate_response]
                 │
         (if all lead fields
          collected & high_intent)
                 │
                 ▼
        [execute_lead_capture]
                 │
                END

State persists across 5-6 turns:
  - Full conversation message history
  - Current intent
  - Lead collection progress (name, email, platform)
  - Whether lead has been captured
"""

import json
import os
import re
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from .intent import detect_intent, get_intent_label
from .tools import capture_lead

# ─────────────────────────────────────────────
# Load Knowledge Base (RAG source)
# ─────────────────────────────────────────────
_KB_PATH = os.path.join(
    os.path.dirname(__file__), "..", "knowledge_base", "autostream_data.json"
)
with open(_KB_PATH, "r", encoding="utf-8") as _f:
    KNOWLEDGE_BASE: dict = json.load(_f)

# Build a flat text representation for RAG context injection
_PLANS_TEXT = "\n".join(
    f"- {p['name']}: ${p['price_monthly']}/month | "
    f"{p['videos_per_month']} videos/month | Max resolution: {p['max_resolution']} | "
    f"AI Captions: {'Yes' if p['ai_captions'] else 'No'} | "
    f"24/7 Support: {'Yes' if p['support_247'] else 'No'}"
    for p in KNOWLEDGE_BASE["plans"]
)
_POLICIES_TEXT = (
    f"Refund Policy: {KNOWLEDGE_BASE['policies']['refund_policy']['summary']}\n"
    f"Support Policy: {KNOWLEDGE_BASE['policies']['support_policy']['summary']}\n"
    f"Cancellation: {KNOWLEDGE_BASE['policies']['cancellation_policy']['summary']}"
)
_FAQS_TEXT = "\n".join(
    f"Q: {faq['question']}\nA: {faq['answer']}"
    for faq in KNOWLEDGE_BASE["faqs"]
)

FULL_KNOWLEDGE_TEXT = f"""
=== AutoStream Plans ===
{_PLANS_TEXT}

=== Company Policies ===
{_POLICIES_TEXT}

=== FAQs ===
{_FAQS_TEXT}
""".strip()


# ─────────────────────────────────────────────
# Agent State Schema
# ─────────────────────────────────────────────
class AgentState(TypedDict):
    # Conversation history (list of {"role": "user"|"assistant", "content": str})
    messages: list[dict]
    # Detected intent for the latest user turn
    intent: str
    # RAG-retrieved context snippet for current turn
    rag_context: str
    # Lead collection fields (collected progressively across turns)
    lead_name: str
    lead_email: str
    lead_platform: str
    # Whether we are actively in lead collection mode
    collecting_lead: bool
    # Whether mock_lead_capture() has been called
    lead_captured: bool
    # Unique session identifier
    session_id: str


# ─────────────────────────────────────────────
# LLM  (OpenRouter — OpenAI-compatible endpoint)
# ─────────────────────────────────────────────
llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.3,
)

SYSTEM_PROMPT = """You are AutoBot, a friendly AI sales assistant for AutoStream — \
an AI-powered automated video editing SaaS for content creators.

Your responsibilities:
1. Answer questions accurately using ONLY the provided knowledge base context.
2. Detect when users show high intent (ready to sign up) and collect their details.
3. Collect name, email, and creator platform (YouTube/Instagram/TikTok/etc.) ONE AT A TIME.
4. NEVER call lead capture before all three details are confirmed.
5. Be warm, concise, and professional.

If the user asks something not in the knowledge base, say:
"I don't have that info handy — reach us at support@autostream.io for details."
"""


# ─────────────────────────────────────────────
# RAG Retrieval
# ─────────────────────────────────────────────
def retrieve_context(query: str) -> str:
    """
    Retrieve relevant knowledge base sections based on query keywords.
    Returns a focused context string to inject into the LLM prompt.
    """
    query_lower = query.lower()
    sections = []

    # Always include plans if pricing/feature keywords present
    pricing_keywords = ["price", "cost", "plan", "basic", "pro", "how much", "feature",
                        "resolution", "4k", "720p", "caption", "video", "unlimited"]
    if any(kw in query_lower for kw in pricing_keywords):
        sections.append("=== AutoStream Plans ===\n" + _PLANS_TEXT)

    # Include policies if relevant
    policy_keywords = ["refund", "cancel", "support", "policy", "24/7", "help"]
    if any(kw in query_lower for kw in policy_keywords):
        sections.append("=== Company Policies ===\n" + _POLICIES_TEXT)

    # Include FAQs if question-like
    faq_keywords = ["youtube", "instagram", "tiktok", "platform", "trial", "free",
                    "upgrade", "export", "publish", "work", "how", "what", "can", "do"]
    if any(kw in query_lower for kw in faq_keywords):
        sections.append("=== FAQs ===\n" + _FAQS_TEXT)

    # Fallback: return full knowledge base
    if not sections:
        return FULL_KNOWLEDGE_TEXT

    return "\n\n".join(sections)


# ─────────────────────────────────────────────
# Helper: Extract lead field from user message
# ─────────────────────────────────────────────
def _extract_email(text: str) -> Optional[str]:
    """Extract email address from text using regex."""
    match = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
    return match.group(0).lower() if match else None


def _extract_platform(text: str) -> Optional[str]:
    """Detect a creator platform mentioned in text."""
    platforms = ["youtube", "instagram", "tiktok", "facebook", "twitter", "x",
                 "linkedin", "twitch", "snapchat", "pinterest"]
    text_lower = text.lower()
    for p in platforms:
        if p in text_lower:
            return p.capitalize()
    return None


def _extract_name(text: str) -> Optional[str]:
    """
    Attempt to extract a name from a short reply.
    Assumes if the user replies with 1–3 words (no @), it's likely their name.
    """
    text = text.strip()
    if len(text.split()) <= 4 and "@" not in text and "." not in text:
        # Exclude obvious non-name phrases
        filler = {"yes", "no", "ok", "okay", "sure", "hi", "hey", "hello", "thanks",
                  "thank you", "great", "good", "alright", "yep", "nope"}
        if text.lower() not in filler:
            return text.title()
    return None


# ─────────────────────────────────────────────
# Graph Node: Classify Intent
# ─────────────────────────────────────────────
def classify_intent_node(state: AgentState) -> AgentState:
    """Detect intent of the latest user message."""
    last_user_msg = next(
        (m["content"] for m in reversed(state["messages"]) if m["role"] == "user"),
        "",
    )
    intent = detect_intent(last_user_msg)
    return {**state, "intent": intent}


# ─────────────────────────────────────────────
# Graph Node: RAG Retrieval
# ─────────────────────────────────────────────
def rag_retrieval_node(state: AgentState) -> AgentState:
    """Retrieve relevant knowledge base context for the current query."""
    last_user_msg = next(
        (m["content"] for m in reversed(state["messages"]) if m["role"] == "user"),
        "",
    )
    context = retrieve_context(last_user_msg)
    return {**state, "rag_context": context}


# ─────────────────────────────────────────────
# Graph Node: Update Lead Collection State
# ─────────────────────────────────────────────
def update_lead_state_node(state: AgentState) -> AgentState:
    """
    Parse the latest user message to extract lead fields progressively.
    Only extracts what's still missing — does not overwrite collected fields.
    Marks collecting_lead=True when high_intent detected.
    """
    last_user_msg = next(
        (m["content"] for m in reversed(state["messages"]) if m["role"] == "user"),
        "",
    )

    updates: dict = {}

    # Enter lead collection mode on high_intent
    if state["intent"] == "high_intent":
        updates["collecting_lead"] = True

    if state.get("collecting_lead") or state["intent"] == "high_intent":
        # Try to fill missing fields from the user's message
        if not state.get("lead_email"):
            email = _extract_email(last_user_msg)
            if email:
                updates["lead_email"] = email

        if not state.get("lead_platform"):
            platform = _extract_platform(last_user_msg)
            if platform:
                updates["lead_platform"] = platform

        if not state.get("lead_name"):
            name = _extract_name(last_user_msg)
            if name:
                updates["lead_name"] = name

    return {**state, **updates}


# ─────────────────────────────────────────────
# Graph Node: Generate Response
# ─────────────────────────────────────────────
def generate_response_node(state: AgentState) -> AgentState:
    """
    Generate an LLM response. If in lead collection mode, prompt for the
    next missing field. Otherwise answer the inquiry using RAG context.
    """
    # Build system prompt with RAG context
    rag_ctx = state.get("rag_context", "")
    system_content = SYSTEM_PROMPT
    if rag_ctx:
        system_content += f"\n\n--- Knowledge Base Context ---\n{rag_ctx}"

    # Add lead collection progress hint if in collection mode
    if state.get("collecting_lead") and not state.get("lead_captured"):
        name = state.get("lead_name", "")
        email = state.get("lead_email", "")
        platform = state.get("lead_platform", "")
        missing = []
        if not name:
            missing.append("full name")
        if not email:
            missing.append("email address")
        if not platform:
            missing.append("creator platform (e.g. YouTube, Instagram, TikTok)")

        if missing:
            system_content += (
                f"\n\n--- Lead Collection Status ---\n"
                f"Collected so far: name={name!r}, email={email!r}, platform={platform!r}\n"
                f"Still needed: {', '.join(missing)}\n"
                f"Your next message MUST ask for ONLY the first missing field: {missing[0]}.\n"
                f"Do NOT ask for multiple fields at once."
            )
        else:
            system_content += (
                "\n\n--- Lead Collection Status ---\n"
                "ALL three fields collected. Confirm the details to the user and "
                "let them know they're all set. The lead capture tool will run automatically."
            )

    # Build message list for LLM
    lc_messages = [SystemMessage(content=system_content)]
    for msg in state["messages"]:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))

    response = llm.invoke(lc_messages)
    ai_reply = response.content

    updated_messages = state["messages"] + [{"role": "assistant", "content": ai_reply}]
    return {**state, "messages": updated_messages}


# ─────────────────────────────────────────────
# Graph Node: Execute Lead Capture
# ─────────────────────────────────────────────
def execute_lead_capture_node(state: AgentState) -> AgentState:
    """
    Call mock_lead_capture() ONLY when all three fields are confirmed present.
    This node is only reached after generate_response confirms collection is complete.
    """
    name = state.get("lead_name", "")
    email = state.get("lead_email", "")
    platform = state.get("lead_platform", "")

    if name and email and platform:
        success = capture_lead(name=name, email=email, platform=platform)
        return {**state, "lead_captured": success}

    return state  # Safety: do nothing if fields are missing


# ─────────────────────────────────────────────
# Routing Functions
# ─────────────────────────────────────────────
def route_after_intent(state: AgentState) -> str:
    """Route to RAG retrieval for inquiries; skip it for greetings/high_intent."""
    if state["intent"] == "inquiry":
        return "rag_retrieval"
    return "update_lead_state"


def route_after_response(state: AgentState) -> str:
    """
    After generating a response, check if all lead fields are now present.
    Only trigger lead capture if collecting AND all three fields are filled
    AND lead has not been captured yet.
    """
    if (
        state.get("collecting_lead")
        and state.get("lead_name")
        and state.get("lead_email")
        and state.get("lead_platform")
        and not state.get("lead_captured")
    ):
        return "execute_lead_capture"
    return "end"


# ─────────────────────────────────────────────
# Build the LangGraph
# ─────────────────────────────────────────────
def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node("classify_intent", classify_intent_node)
    workflow.add_node("rag_retrieval", rag_retrieval_node)
    workflow.add_node("update_lead_state", update_lead_state_node)
    workflow.add_node("generate_response", generate_response_node)
    workflow.add_node("execute_lead_capture", execute_lead_capture_node)

    # Entry point
    workflow.set_entry_point("classify_intent")

    # classify_intent → (rag_retrieval | update_lead_state)
    workflow.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "rag_retrieval": "rag_retrieval",
            "update_lead_state": "update_lead_state",
        },
    )

    # rag_retrieval → update_lead_state (always)
    workflow.add_edge("rag_retrieval", "update_lead_state")

    # update_lead_state → generate_response (always)
    workflow.add_edge("update_lead_state", "generate_response")

    # generate_response → (execute_lead_capture | END)
    workflow.add_conditional_edges(
        "generate_response",
        route_after_response,
        {
            "execute_lead_capture": "execute_lead_capture",
            "end": END,
        },
    )

    # execute_lead_capture → END
    workflow.add_edge("execute_lead_capture", END)

    return workflow.compile()


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────
_graph = build_graph()


def create_initial_state(session_id: str = "") -> AgentState:
    """Create a fresh agent state for a new conversation session."""
    import os as _os
    return AgentState(
        messages=[],
        intent="",
        rag_context="",
        lead_name="",
        lead_email="",
        lead_platform="",
        collecting_lead=False,
        lead_captured=False,
        session_id=session_id or _os.urandom(8).hex(),
    )


def run_agent(user_message: str, state: Optional[AgentState] = None) -> AgentState:
    """
    Process one user message and return the updated agent state.

    Maintains full conversation memory across turns — pass the returned
    state back on the next call to continue the conversation.

    Args:
        user_message: The user's latest input.
        state:        Previous state (None for a new conversation).

    Returns:
        Updated AgentState including the assistant's reply in messages[-1].
    """
    if state is None:
        state = create_initial_state()

    state["messages"].append({"role": "user", "content": user_message})
    return _graph.invoke(state)


def get_last_reply(state: AgentState) -> str:
    """Convenience helper to extract the latest assistant message."""
    for msg in reversed(state["messages"]):
        if msg["role"] == "assistant":
            return msg["content"]
    return ""
