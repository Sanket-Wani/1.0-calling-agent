# OutboundAI

Production-grade AI outbound voice calling SaaS — Gemini Live + Vobiz SIP + LiveKit + Supabase.

## Architecture

- **agent.py** — LiveKit worker, Gemini Live realtime voice agent
- **server.py** — FastAPI backend on port 8000 (REST + APScheduler for campaigns)
- **db.py** — Async Supabase operations
- **tools.py** — 9 LLM function tools (booking, transfer, SMS, Cal.com, memory, etc.)
- **prompts.py** — Default appointment-booking system prompt + builder
- **ui/index.html** — Single-file dashboard (12 tabs, vanilla JS + Chart.js CDN)

## Quick Start

### 1. Supabase
Run `supabase_schema.sql` once in Supabase Dashboard → SQL Editor.

### 2. Local dev
```bash
cp .env.example .env
# fill in keys
pip install -r requirements.txt
sh start.sh
```

Open http://localhost:8000

### 3. First-time UI setup
1. **⚙️ Settings** → fill LiveKit, Gemini, Vobiz keys → Save each group
2. Click **⚡ Create SIP Trunk in LiveKit** under Vobiz section
3. **✏️ AI Prompt** → customise for your business
4. **🤖 Agents** → create at least one profile
5. **📞 Single Call** → test with your number

## Deploy on Coolify

1. Push to GitHub
2. Coolify → New Resource → Dockerfile detected
3. Set all env vars from `.env.example`
4. Set port `8000`
5. Deploy

## Critical Architecture Rules

See spec for full details. Key points:
- **Dial-first**: `wait_until_answered=True` BEFORE `session.start()`
- **Never `close_on_disconnect=True`** with SIP — drops on audio blips
- **Use `EndSensitivity.END_SENSITIVITY_LOW`** (full string, not `LOW`)
- **Gemini 3.1 / 2.5 speak autonomously** — don't call `generate_reply()`
- All 3 silence-prevention configs required (SessionResumption + ContextWindowCompression + RealtimeInputConfig)

## Costs (per minute)

| Service | ₹/min |
|---|---|
| Vobiz SIP | 1.00 |
| LiveKit | 0.17 |
| Gemini Live | 0.03 |
| **Total** | **≈ 1.20** |

A 2-minute call ≈ ₹2.40.
