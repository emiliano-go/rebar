# Connecting REBAR to External Harnesses (Concrete, OpenAI SDK, IDEs)

REBAR exposes a local OpenAI-compatible HTTP surface (`http://127.0.0.1:8791/v1`) so any external harness or IDE can talk to the full integrated Mixture of Organs on CPU without PyTorch or a GPU.

## 1. Quick Local Setup (60 Seconds)

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
make install
make doctor
make serve
```

Default endpoint: `http://127.0.0.1:8791/v1` (override with `HOST` and `PORT`, and set `REBAR_API_KEY`).

## 2. Concrete (`dsh-rebar`)

Point Concrete's model provider configuration to your local REBAR server:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8791/v1"
export OPENAI_API_KEY="${REBAR_API_KEY:-dev-secret}"
export REBAR_MODEL="rebar"
```

Concrete sends multi-turn chat messages and MCP tool schemas directly through `/v1/chat/completions`, which routes every turn through `organ/graph/big_loop.py` and `TurnGraph`.

## 3. OpenAI Python SDK / Aider / Continue / OpenWebUI

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8791/v1",
    api_key="dev-secret",
)

resp = client.chat.completions.create(
    model="rebar",
    messages=[{"role": "user", "content": "Summarize our Q3 cloud spend."}],
)
print(resp.choices[0].message.content)
```

- **Aider:** `aider --openai-api-base http://127.0.0.1:8791/v1 --openai-api-key dev-secret --model openai/rebar`
- **Continue / Cursor / OpenWebUI:** add a custom OpenAI-compatible provider with Base URL `http://127.0.0.1:8791/v1`, API Key `dev-secret`, and Model ID `rebar`.

## 4. Portable `.rebarpack` Distribution

Bundle the CQ3 writer, support heads, tokenizer, and manifest into one portable archive:

```bash
make pack
```

This runs `scripts/build_rebarpack.py` and produces a verifiable `.rebarpack` bundle that runs on any CPU machine (zero PyTorch required).
