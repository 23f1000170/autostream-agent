"""
main.py — Interactive CLI for AutoStream AI Agent.
Run this file to chat with AutoBot in your terminal.

Usage:
    python main.py
"""

import os
import sys

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

# Load GOOGLE_API_KEY from .env
load_dotenv()

if not os.getenv("OPENROUTER_API_KEY"):
    print("❌ ERROR: OPENROUTER_API_KEY not found.")
    print("   → Create a .env file and add: OPENROUTER_API_KEY=your-openrouter-key-here")
    print("   → Get your free key at: https://openrouter.ai/keys")
    exit(1)

from agent.graph import run_agent, get_last_reply, create_initial_state
from agent.intent import detect_intent, get_intent_label

# ─────────────────────────────────────────────
# ANSI colors for a nicer terminal experience
# ─────────────────────────────────────────────
CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

BANNER = f"""
{CYAN}{BOLD}============================================
   AutoStream AI Agent
   Powered by LangGraph + GPT-4o-mini
============================================{RESET}
Type {YELLOW}'exit'{RESET} or {YELLOW}'quit'{RESET} to end the session.
"""

def main():
    print(BANNER)

    state = create_initial_state()
    turn = 0

    # Opening message from the bot
    opening = (
        "Hi there! I'm AutoBot, your AutoStream assistant.\n"
        "I can tell you about our pricing plans, features, and policies, "
        "or help you get started with a subscription. How can I help you today?"
    )
    print(f"{GREEN}{BOLD}AutoBot:{RESET} {opening}\n")

    while True:
        try:
            user_input = input(f"{CYAN}{BOLD}You:{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{YELLOW}Session ended. Goodbye!{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "bye", "goodbye"):
            print(f"{GREEN}{BOLD}AutoBot:{RESET} Thanks for chatting! Have a great day. 👋")
            break

        turn += 1

        # Detect and show intent label (useful for demo video)
        intent = detect_intent(user_input)
        label  = get_intent_label(intent)
        print(f"  {YELLOW}[Intent: {label}]{RESET}")

        # Run agent
        try:
            state = run_agent(user_input, state)
        except Exception as e:
            print(f"{RED}❌ Agent error: {e}{RESET}")
            print(f"   Make sure your OPENROUTER_API_KEY is valid (get it free at openrouter.ai/keys).")
            continue

        reply = get_last_reply(state)
        print(f"\n{GREEN}{BOLD}AutoBot:{RESET} {reply}\n")

        # Show lead capture confirmation if it just happened
        if state.get("lead_captured"):
            print(f"  {GREEN}[OK] Lead successfully captured in leads.json{RESET}\n")


if __name__ == "__main__":
    main()
