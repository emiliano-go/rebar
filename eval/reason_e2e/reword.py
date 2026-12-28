"""Reword the user turns of a question set with the local Dory server (OpenAI-compatible chat).
Gold answers are untouched. A rewording is kept only if every number, ISO date and capitalised
name in the original survives in it; otherwise the original turn is kept and counted.

    python eval/reason_e2e/reword.py --qs <in.jsonl> --out <out.jsonl> [--port 8810]
"""
import argparse
import json
import re
import urllib.request

KEEP = re.compile(r"\d[\d,]*(?:\.\d+)?|\b[A-Z][a-z]+(?: [A-Z][a-z]+)?\b")
PROMPT = ("Rewrite the message below in different, natural everyday wording. Keep every number, "
          "date, name and unit exactly as written, and keep the same question. Output only the "
          "rewritten message, nothing else.\n\nMessage: {}")


def reword(port, text):
    body = json.dumps({"model": "dory2", "messages": [{"role": "user", "content": PROMPT.format(text)}],
                       "temperature": 0.8, "max_tokens": 220}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        out = json.loads(resp.read())["choices"][0]["message"]["content"] or ""
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip().strip('"').strip()
    return out


def kept(original, new):
    return bool(new) and all(tok in new for tok in set(KEEP.findall(original)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8810)
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.qs)]
    kept_n = kept_fail = 0
    with open(a.out, "w") as f:
        for row in rows:
            turns = []
            for t in row["turns"]:
                new = reword(a.port, t)
                if kept(t, new):
                    turns.append(new)
                    kept_n += 1
                else:
                    turns.append(t)
                    kept_fail += 1
            f.write(json.dumps({**row, "turns": turns, "orig_turns": row["turns"]}) + "\n")
    print(f"reworded={kept_n} kept_original={kept_fail}")


if __name__ == "__main__":
    main()
