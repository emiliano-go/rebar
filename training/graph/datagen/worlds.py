"""Simulated worlds with real state: seeded records per domain, linked by id, plus truth queries.

A world is a deterministic function of its index. Organs (episodes.py) answer tool calls from
these records, and gold expectations are computed from the same queries, so a trace is kept
only when the executor's observed statuses and values agree with the world.

Domains: contact, order, ticket, invoice, inventory, event (train) and file, thread (held out
by entity). Worlds are split by index: indices with `index % 10 == 9` are held-out worlds.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

FIRST = ("Maria", "Liam", "Priya", "Tomasz", "Aiko", "Omar", "Lena", "Diego", "Fatima", "Noah",
         "Ines", "Kofi", "Hana", "Mateus", "Sofia", "Ravi", "Elena", "Yusuf", "Grace", "Mikhail",
         "Amara", "Jonas", "Chloe", "Dev", "Leila", "Hugo", "Mei", "Samir", "Nadia", "Oscar")
LAST = ("Okafor", "Lindqvist", "Patel", "Novak", "Tanaka", "Haddad", "Berg", "Ortiz", "Rahman",
        "Kim", "Silva", "Mensah", "Ivanova", "Costa", "Rossi", "Iyer", "Dubois", "Aziz", "Park",
        "Moreau", "Kowalski", "Adeyemi", "Nakamura", "Schmidt", "Reyes", "Fischer", "Khan", "Ng")


@dataclass(frozen=True)
class Domain:
    name: str
    prefix: str
    enum: str                       # the enumerable field, filtered by list and count
    values: tuple[str, ...]
    text: str                       # the free-text field, matched by search
    texts: tuple[str, ...]          # pool for the text field (contact uses generated names)
    link: str | None = None         # field holding an id of `link_domain`
    link_domain: str | None = None


DOMAINS: dict[str, Domain] = {d.name: d for d in (
    Domain("contact", "CT", "tier", ("gold", "silver", "bronze"), "name", (),
           None, None),
    Domain("order", "ORD", "status", ("pending", "shipped", "delivered", "cancelled"), "summary",
           ("2x blue mug", "steel bolt box", "desk lamp", "monitor stand", "usb hub", "cable kit"),
           "customer_id", "contact"),
    Domain("ticket", "TK", "status", ("open", "pending", "closed"), "title",
           ("login fails", "refund request", "wrong address", "app crash", "billing question",
            "slow sync"), "assignee_id", "contact"),
    Domain("invoice", "INV", "status", ("open", "paid", "void"), "memo",
           ("march retainer", "hardware order", "support plan", "setup fee", "travel"),
           "owner_id", "contact"),
    Domain("inventory", "SKU", "warehouse", ("north", "south", "east"), "name",
           ("steel bolt", "blue mug", "desk lamp", "usb hub", "cable kit", "monitor stand"),
           None, None),
    Domain("event", "EV", "day", ("mon", "tue", "wed", "thu", "fri"), "title",
           ("sync", "budget review", "onboarding call", "demo", "retro"),
           "attendee_id", "contact"),
    Domain("file", "F", "folder", ("finance", "legal", "hr", "eng"), "name",
           ("q3 forecast", "vendor contract", "leave policy", "api design", "roadmap"),
           None, None),
    Domain("thread", "TH", "channel", ("email", "chat", "sms"), "subject",
           ("invoice question", "launch plan", "server alert", "lunch", "design review"),
           None, None),
)}
TRAIN_DOMAINS = ("contact", "order", "ticket", "invoice", "inventory", "event")
ENTITY_DOMAINS = ("file", "thread")


@dataclass
class World:
    world_id: str
    records: dict[str, dict[str, dict[str, Any]]]

    def get(self, domain: str, rid: str) -> dict[str, Any] | None:
        return self.records[domain].get(rid)

    def ids(self, domain: str) -> list[str]:
        return sorted(self.records[domain])

    def filter(self, domain: str, field: str, value: str) -> list[str]:
        return sorted(rid for rid, rec in self.records[domain].items() if rec[field] == value)

    def search(self, domain: str, query: str) -> list[str]:
        q = query.lower()
        text = DOMAINS[domain].text
        return sorted(rid for rid, rec in self.records[domain].items()
                      if q in str(rec[text]).lower())

    def linked(self, domain: str, rid: str) -> tuple[str, str] | None:
        """(link_domain, linked id) for a record with a link field, else None."""
        dom = DOMAINS[domain]
        if dom.link is None:
            return None
        rec = self.records[domain].get(rid)
        if rec is None:
            return None
        return dom.link_domain, rec[dom.link]

    def ids_with_text_token(self, domain: str) -> list[str]:
        return self.ids(domain)


def _new_id(rng: random.Random, prefix: str, used: set[str]) -> str:
    while True:
        rid = f"{prefix}-{rng.randint(1000, 9999)}"
        if rid not in used:
            used.add(rid)
            return rid


def generate_world(index: int) -> World:
    """World `index`: a deterministic seeded state for all domains."""
    rng = random.Random(f"world:{index}")
    world_id = f"w{index:05d}"
    records: dict[str, dict[str, dict[str, Any]]] = {}
    contact_ids: list[str] = []
    for name in ("contact", "order", "ticket", "invoice", "inventory", "event", "file", "thread"):
        dom = DOMAINS[name]
        used: set[str] = set()
        store: dict[str, dict[str, Any]] = {}
        count = rng.randint(10, 20)
        for _ in range(count):
            rid = _new_id(rng, dom.prefix, used)
            if name == "contact":
                text = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            else:
                text = rng.choice(dom.texts)
            rec: dict[str, Any] = {"id": rid, dom.enum: rng.choice(dom.values), dom.text: text}
            if dom.link is not None:
                pool = contact_ids if dom.link_domain == "contact" else []
                rec[dom.link] = rng.choice(pool) if pool else None
            store[rid] = rec
        if name == "contact":
            contact_ids = sorted(store)
        records[name] = store
    # Second pass: links that point at contacts need the contact ids, which exist now.
    for name in ("order", "ticket", "invoice", "event"):
        dom = DOMAINS[name]
        for rec in records[name].values():
            rec[dom.link] = rng.choice(contact_ids)
    return World(world_id=world_id, records=records)


def world_index(split_pool: str, rng: random.Random) -> int:
    """A world index from the train pool (index % 10 != 9) or the held-out pool."""
    while True:
        index = rng.randint(0, 4999)
        held = index % 10 == 9
        if (split_pool == "heldout") == held:
            return index
