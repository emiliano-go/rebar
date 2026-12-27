"""Typed requests sampled from the tool registry, phrased by local Dory, labels from code.

  python -m training.understand.data   (Dory server on 127.0.0.1:8810)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
from pathlib import Path

from organ.graph.understand import Tool, from_registry
from training.decision.wording import chat

REGISTRY = "/data/agent-work/wt-voice-mcp/tools_registry.json"
OUT = Path("/data/agent-work/understand/phrased.jsonl")
HELD_TOOLS = ("books", "subscriptions")  # never trained on: they measure new tools

_P = ["Ana", "Marta", "Joao", "Priya", "Sam", "my mum", "my boss", "Dr. Weber", "Lucia", "Ken"]
VALUES = {
    "person": _P,
    "date": ["today", "tomorrow", "friday", "next monday", "3 may", "the 14th", "next week"],
    "time": ["4pm", "9:30", "noon", "seven tonight", "quarter past two"],
    "place": ["Leeds", "the office", "Room 4", "Porto", "the clinic"],
    "money": ["4.50", "12", "30 euros", "$89", "7.20"],
    "number": ["2", "three", "6", "a dozen"],
    "value": ["blue", "42", "weekly", "high priority", "peanuts", "DHL", "manager", "B-214",
              "call back monday", "north region", "green folder"],
}
ITEMS = {
    "expenses": ["coffee", "lunch", "a taxi", "groceries", "new shoes", "the phone bill"],
    "shopping": ["oat milk", "eggs", "bin bags", "olive oil", "dog food", "batteries"],
    "meetings": ["standup", "dentist appointment", "budget review", "haircut", "piano lesson"],
    "contacts": _P[:5] + ["Tariq", "Olga"],
    "facts": ["wifi password", "sister's name", "shoe size", "allergy", "favourite colour"],
    "tasks": ["fix the gate", "renew passport", "send the report", "water the plants"],
    "subscriptions": ["Netflix", "the gym", "Spotify", "cloud storage"],
    "books": ["Dune", "Emma", "Hamlet", "The Martian", "Beowulf"],
    "issues": ["the login bug", "printer jam", "slow sync", "broken export"],
    "invoices": ["the Acme invoice", "invoice 204", "the design bill"],
    "crm": ["the Globex deal", "Northwind renewal", "the hospital lead"],
    "inventory": ["M6 bolts", "toner", "safety gloves", "HDMI cables"],
    "meds": ["ibuprofen", "vitamin D", "the inhaler", "antibiotics"],
    "travel": ["the Lisbon trip", "Tokyo in spring", "the ski weekend"],
    "jobs": ["backend role at Initech", "the museum job", "junior analyst post"],
    "messages": ["the rent reminder", "the birthday note", "the status update"],
    "procedures": ["server restart", "closing the shop", "the onboarding steps"],
    "orders": ["the chair order", "order 5531", "new monitors"],
    "quotes": ["the roofing quote", "catering estimate", "the van quote"],
    "payments": ["rent", "the plumber", "school fees"],
    "projects": ["website redesign", "the garden project", "Project Falcon"],
    "employees": _P[:3] + ["Tariq", "Olga"],
    "leave": ["annual leave", "sick day", "parental leave"],
    "shipments": ["the parcel to Porto", "shipment 88", "the pallet of paper"],
    "contracts": ["the lease", "the cleaning contract", "the NDA with Initech"],
    "assets": ["the company laptop", "the projector", "the delivery van"],
    "campaigns": ["spring sale", "the newsletter push", "back to school"],
    "goals": ["run 10k", "save for a car", "learn Portuguese"],
    "notes": ["gift ideas", "the wifi setup", "recipe for dal"],
    "reminders": ["call the plumber", "take out the bins", "pay the fine"],
    "approvals": ["the travel budget", "the new hire", "the software purchase"],
    "documents": ["the tax return", "the floor plan", "meeting minutes"],
    "outbox": ["the reply to the landlord", "the invoice email"],
}
MEAN = {"create": "add or record something in", "edit": "change something already in",
        "delete": "remove something from", "query": "look something up in",
        "total": "ask for a total or a count from"}
STYLES = ["casual, lowercase", "short and blunt", "polite full sentences", "with typos and slang",
          "as part of a longer remark", "a non-native English speaker"]


def sample(rng: random.Random, tool: Tool) -> dict:
    action = rng.choice(tool.actions)
    values: dict[str, str] = {}
    for name, kind in tool.fields.items():
        kind = kind.split("@")[0]
        main = name in ("title", "item")
        wanted = (main and action != "total") or (not main and rng.random() < 0.3)
        if not wanted or kind == "boolean":
            continue
        pool = ITEMS[tool.name] if main else VALUES.get(kind)
        if pool:
            values[name] = rng.choice(pool)
    if action == "create" and "amount" in tool.fields:
        values.setdefault("amount", rng.choice(VALUES["money"]))
    return {"tool": tool.name, "action": action, "values": values}


def phrase(job: tuple[Tool, dict, str]) -> list[dict]:
    tool, request, style = job
    words = ", ".join(f"'{v}'" for v in request["values"].values())
    include = f" Each message must contain these exact words: {words}." if words else ""
    lines = chat("You write what a person TYPES TO their assistant. One message per line, no "
                 "numbering, never answer.",
                 f"The person wants to {MEAN[request['action']]} their {tool.name} list "
                 f"({tool.description}).{include} Write 5 very different messages, {style}.", 300)
    out = []
    for line in lines:
        low = line.lower()
        if 4 <= len(line) <= 200 and all(v.lower() in low for v in request["values"].values()):
            out.append({**request, "text": line})
    return out


def main(count: int = 6600) -> None:
    rng = random.Random(1)
    registry = json.loads(Path(REGISTRY).read_text())
    rows = registry["tools"] if isinstance(registry, dict) and "tools" in registry else registry
    if isinstance(rows, dict):
        rows = [dict(v, name=k) for k, v in rows.items()]
    tools = from_registry(rows)
    jobs = []
    for i in range(count):
        tool = tools[i % len(tools)]
        jobs.append((tool, sample(rng, tool), rng.choice(STYLES)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with OUT.open("w") as fh, cf.ThreadPoolExecutor(4) as pool:
        for n, got in enumerate(pool.map(phrase, jobs), 1):
            for row in got:
                fh.write(json.dumps(row) + "\n")
                kept += 1
            if n % 200 == 0:
                print(f"== phrased {n}/{count} kept {kept}", flush=True)
    print(f"== PHRASED {kept}", flush=True)


if __name__ == "__main__":
    main()
