#!/usr/bin/env python3
"""rebar through the official OpenAI Python SDK, with streaming and confirms.

    pip install openai
    REBAR_API_KEY=choose-something python integrations/openai_python_example.py --stream

The server is the OpenAI-compatible rebar API (default http://127.0.0.1:8791/v1).
The last user message is the turn; earlier messages only identify the session,
so keep the history prefix stable when you expect a pending confirmation.
"""
import argparse
import os
import sys

from openai import APIStatusError, OpenAI


def plain(client, model, message):
    """One non-streaming turn; returns (content, reasoning)."""
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": message}])
    choice = r.choices[0]
    reasoning = getattr(choice.message, "reasoning_content", "") or ""
    return choice.message.content or "", reasoning


def streaming(client, model, message):
    """One streaming turn; prints reasoning live, returns the answer."""
    parts = []
    stream = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": message}],
        stream=True)
    for chunk in stream:
        if not chunk.choices:
            continue  # the optional usage frame has choices: []
        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:
            sys.stderr.write(reasoning)
        if delta.content:
            parts.append(delta.content)
    return "".join(parts)


def confirm_flow(client, model):
    """A destructive turn followed by confirm, re-sending the history."""
    history = [{"role": "user", "content": "add milk to my shopping list"}]
    r = client.chat.completions.create(model=model, messages=history)
    print("turn 1:", r.choices[0].message.content)

    history += [
        {"role": "assistant", "content": r.choices[0].message.content or ""},
        {"role": "user", "content": "remove the milk from my shopping list"},
    ]
    r = client.chat.completions.create(model=model, messages=history)
    print("turn 2:", r.choices[0].message.content)

    # "confirm" reaches the pending gate only in the same session, and the
    # session id defaults to the hash of the first user message.
    history += [
        {"role": "assistant", "content": r.choices[0].message.content or ""},
        {"role": "user", "content": "confirm"},
    ]
    r = client.chat.completions.create(model=model, messages=history)
    print("turn 3:", r.choices[0].message.content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get(
        "REBAR_BASE_URL", "http://127.0.0.1:8791/v1"))
    ap.add_argument("--model", default=os.environ.get("REBAR_MODEL", "rebar"))
    ap.add_argument("--message", default="hello")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--confirm-flow", action="store_true")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=os.environ.get(
        "REBAR_API_KEY", "local"))
    try:
        if args.confirm_flow:
            confirm_flow(client, args.model)
        elif args.stream:
            sys.stdout.write(streaming(client, args.model, args.message) + "\n")
        else:
            content, _reasoning = plain(client, args.model, args.message)
            print(content)
    except APIStatusError as exc:
        # 401 bad key, 400 bad shape, 429 rate limit, 503 busy, ...
        print("HTTP %s: %s" % (exc.status_code, exc.message), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
