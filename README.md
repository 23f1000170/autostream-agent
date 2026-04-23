# 🎬 AutoStream AI Agent

> A conversational AI sales agent for **AutoStream** — an AI-powered automated video editing SaaS for content creators.  
> Built with **LangGraph + GPT-4o-mini** for the ServiceHive / Inflx Machine Learning Intern assignment.

---

## 📁 Project Structure

```
autostream-agent/
├── agent/
│   ├── __init__.py          # Public API exports
│   ├── graph.py             # LangGraph state machine + RAG pipeline
│   ├── intent.py            # 3-class intent detection (regex-based)
│   └── tools.py             # mock_lead_capture() + lead store
├── knowledge_base/
│   └── autostream_data.json # Pricing, plans, policies, FAQs
├── tests/
│   └── test_conversation.py # 35+ unit & integration tests
├── leads.json               # Auto-generated lead store (git-ignored)
├── .env.example             # API key template
├── requirements.txt
└── README.md
```

---

## ⚡ How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/autostream-agent.git
cd autostream-agent
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Your OpenAI API Key

```bash
# Copy the template
cp .env.example .env

# Open .env and add your key
OPENAI_API_KEY=sk-your-openai-api-key-here
```

### 5. Run the Agent (Interactive CLI)

```python
# Run from the project root
python -c "
from dotenv import load_dotenv
load_dotenv()
from agent.graph import run_agent, get_last_reply, create_initial_state

state = create_initial_state()
print('AutoBot: Hi! I am AutoBot, your AutoStream assistant. How can I help you today?')

while True:
    user_input = input('You: ').strip()
    if user_input.lower() in ('exit', 'quit', 'bye'):
        break
    state = run_agent(user_input, state)
    print(f'AutoBot: {get_last_reply(state)}')
"
```

### 6. Run Tests

```bash
pytest tests/ -v
```

Expected: **35+ tests passing** across intent detection, RAG, lead capture, and KB integrity.

---

## 🏗️ Architecture Explanation (~200 words)

### Why LangGraph?

LangGraph was chosen over AutoGen because it provides **explicit, inspectable state management** via a typed `StateGraph`. Every node in the conversation pipeline — intent classification, RAG retrieval, response generation, and lead capture — is a distinct, testable function. This makes the agent's decision logic transparent and easy to extend, which is critical for a production deployment where incorrect lead captures or premature tool calls would damage user trust.

### How State is Managed

State is a `TypedDict` (`AgentState`) that persists across all conversation turns. It tracks the full message history (enabling true multi-turn memory), the detected intent, RAG context for the current turn, and progressive lead collection fields (`lead_name`, `lead_email`, `lead_platform`). The agent uses **conditional edges** to route each turn through the correct pipeline: inquiry messages trigger RAG retrieval before response generation; high-intent messages trigger the lead collection sub-flow. Critically, `mock_lead_capture()` is only invoked once all three fields are non-empty — enforced by both the routing logic and a validation guard in `tools.py`. This architecture cleanly separates concerns and supports the 5–6 turn memory requirement without any external memory store.

---

## 💬 WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, you would use the **WhatsApp Business API (Meta Cloud API)** with a webhook receiver:

### Architecture

```
WhatsApp User
     │
     ▼  (sends message)
Meta Cloud API
     │
     ▼  (HTTP POST webhook)
FastAPI / Flask Server  ──►  AutoStream Agent (LangGraph)
     │                              │
     │◄─────────────────────────────┘
     │  (calls WhatsApp Send Message API)
     ▼
WhatsApp User receives reply
```

### Step-by-Step Integration

**1. Register a WhatsApp Business App**
- Create a Meta Developer account at [developers.facebook.com](https://developers.facebook.com)
- Set up a WhatsApp Business App and get a `PHONE_NUMBER_ID` and `ACCESS_TOKEN`

**2. Create a Webhook Endpoint**

```python
# whatsapp_webhook.py
from fastapi import FastAPI, Request
import httpx, os, json
from agent.graph import run_agent, get_last_reply

app = FastAPI()

# In-memory session store (use Redis in production)
sessions: dict = {}

WHATSAPP_TOKEN = os.getenv("WHATSAPP_ACCESS_TOKEN")
PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN")

@app.get("/webhook")
async def verify_webhook(request: Request):
    """Meta webhook verification handshake."""
    params = dict(request.query_params)
    if params.get("hub.verify_token") == VERIFY_TOKEN:
        return int(params["hub.challenge"])
    return {"error": "Invalid verify token"}, 403

@app.post("/webhook")
async def receive_message(request: Request):
    """Receive incoming WhatsApp messages and respond via the agent."""
    body = await request.json()

    try:
        entry = body["entry"][0]["changes"][0]["value"]
        message = entry["messages"][0]
        from_number = message["from"]          # User's WhatsApp number (session key)
        user_text = message["text"]["body"]
    except (KeyError, IndexError):
        return {"status": "ignored"}

    # Load or create session state for this user
    state = sessions.get(from_number)
    state = run_agent(user_text, state)
    sessions[from_number] = state             # Persist multi-turn state

    reply_text = get_last_reply(state)
    await _send_whatsapp_message(from_number, reply_text)
    return {"status": "ok"}

async def _send_whatsapp_message(to: str, text: str):
    url = f"https://graph.facebook.com/v19.0/{PHONE_NUMBER_ID}/messages"
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}", "Content-Type": "application/json"}
    payload = {"messaging_product": "whatsapp", "to": to, "text": {"body": text}}
    async with httpx.AsyncClient() as client:
        await client.post(url, headers=headers, json=payload)
```

**3. Expose the Webhook**

```bash
# For local development, use ngrok to get a public URL
ngrok http 8000
# Then set webhook URL in Meta Developer Console:
# https://your-ngrok-url.ngrok.io/webhook
```

**4. Production Considerations**
- Replace in-memory `sessions` dict with **Redis** for persistence across restarts and horizontal scaling
- Add **message deduplication** using WhatsApp's `message_id`
- Use **async LangGraph** (`ainvoke`) for non-blocking response handling under load
- Store `WHATSAPP_ACCESS_TOKEN`, `PHONE_NUMBER_ID`, and `VERIFY_TOKEN` in environment variables / secrets manager

---

## 🎯 Conversation Flow

```
Step 1 — Greeting
  User:  "Hi, tell me about your pricing."

Step 2 — RAG Retrieval (inquiry intent)
  Agent: Retrieves pricing from knowledge_base/autostream_data.json
         "AutoStream offers two plans:
          • Basic: $29/month — 10 videos, 720p
          • Pro: $79/month — Unlimited videos, 4K, AI captions"

Step 3 — Intent Shift
  User:  "That sounds good, I want to try the Pro plan for my YouTube channel."

Step 4 — Lead Qualification (high_intent detected)
  Agent: "Great! I'd love to get you started. May I have your full name?"
  User:  "Jane Doe"
  Agent: "Thanks Jane! What's your email address?"
  User:  "jane@example.com"

Step 5 — Tool Execution
  → mock_lead_capture("Jane Doe", "jane@example.com", "YouTube")
  → prints: "Lead captured successfully: Jane Doe, jane@example.com, YouTube"
```

---

## 💳 AutoStream Plans

| Feature              | Basic Plan     | Pro Plan         |
|----------------------|----------------|------------------|
| **Price**            | $29/month      | $79/month        |
| **Videos/month**     | 10             | Unlimited        |
| **Resolution**       | 720p           | 4K Ultra HD      |
| **AI Captions**      | ❌             | ✅               |
| **24/7 Support**     | ❌             | ✅               |

### Company Policies
- **Refund**: No refunds after **7 days**
- **Support**: 24/7 support available **only on Pro plan**
- **Cancellation**: Cancel anytime, no fees

---

## 🧪 Test Coverage

| Category              | Tests |
|-----------------------|-------|
| Intent Detection      | 17    |
| RAG Retrieval         | 6     |
| Lead Capture / Tools  | 11    |
| Knowledge Base        | 12    |
| Conversation State    | 2     |
| **Total**             | **48**|

---

## 📄 License

MIT © ServiceHive Inflx Intern Assignment
