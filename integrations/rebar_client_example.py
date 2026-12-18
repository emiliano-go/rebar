#!/usr/bin/env python3
"""Run the dependency-free Rebar client against a local server.

    export REBAR_BASE_URL=http://127.0.0.1:8791
    export REBAR_API_KEY=...        # only needed when the server has a key
    .venv/bin/python integrations/rebar_client_example.py

It reads health and models, sends one non-streaming and one streaming chat
turn, and declines a pending write if the server armed one (declining keeps
the example read-only).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebar_client import RebarClient  # noqa: E402


def main():
    base = os.environ.get("REBAR_BASE_URL", "http://127.0.0.1:8791")
    key = os.environ.get("REBAR_API_KEY") or None
    with RebarClient(base, api_key=key) as client:
        health = client.health()
        print("health: ok=%s model=%s tier=%s"
              % (health.get("ok"), health.get("model"), health.get("tier")))
        print("models:", ", ".join(m["id"] for m in client.models()["data"]))

        reply = client.chat([
            {"role": "user", "content": "hi"},
        ])
        print("\nchat:\n" + reply["choices"][0]["message"]["content"])
        print("usage:", reply.get("usage"))

        print("\nstream:")
        stream = client.chat([
            {"role": "user", "content": "hi"},
        ], stream=True)
        for event in stream:
            delta = (event.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content"):
                print(delta["content"], end="")
        print("\naggregate:", stream.result["choices"][0]["message"]["content"])

        # Pending writes are answered in the same session. Decline instead of
        # writing so the example leaves the workspace unchanged.
        armed = client.chat("i spent 12.50 euros")
        text = armed["choices"][0]["message"]["content"]
        if "Ready to save" in text:
            declined = client.decline()
            print("\ndeclined:\n"
                  + declined["choices"][0]["message"]["content"])
        else:
            print("\n(no pending write to decline)")


if __name__ == "__main__":
    main()
