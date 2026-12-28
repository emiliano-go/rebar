"""Send each question to a running engine (turns in order, with the replies kept as history),
score the final reply against the gold answer in code, and save every raw reply.

    python eval/reason_e2e/run.py --port 8803 --qs <jsonl> --out <jsonl>
Verdicts: correct, wrong (an answer that is not the gold), decline (no answer, says so),
web_fallback (the engine answered from a web search), error (the engine failed on the turn).
"""
import argparse
import collections
import json
import re
import time
import urllib.request

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
WEB = re.compile(r"\bweb\b", re.I)
WEB_TEXT = re.compile(r"searched the web|i searched|search results", re.I)
DECLINE = re.compile(r"\b(i don'?t know|i do not know|i'?m not sure|i am not sure|cannot|can'?t|"
                     r"don'?t have|do not have|unable|no information|not enough|need more|"
                     r"could you (?:tell|share|provide)|which one)\b", re.I)


ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


def ask(port, messages):
    """The reply text and the engine's route note (reasoning_content, e.g. "Math: done")."""
    body = json.dumps({"model": "rebar", "messages": messages}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())
    msg = data["choices"][0]["message"]
    return msg.get("content") or "", msg.get("reasoning_content") or ""


def judge(reply, gold, route=""):
    if WEB.search(route) or WEB_TEXT.search(reply):
        return "web_fallback"  # an answer from a web page is never a reasoning answer
    if isinstance(gold, str):
        low = reply.lower()
        if "|" in gold:  # winner|loser: name the winner and not the loser
            win, lose = gold.split("|")
            if win in low and lose not in low:
                return "correct"
            return "decline" if DECLINE.search(low) else "wrong"
        if gold.lower() in low:
            return "correct"
        return "decline" if DECLINE.search(low) else "wrong"
    nums = [float(x.replace(",", "")) for x in NUM.findall(ISO.sub(" ", reply))]
    if nums and abs(nums[-1] - float(gold)) < 1e-6 + 1e-3 * abs(float(gold)):
        return "correct"
    if not nums or DECLINE.search(reply):
        return "decline"
    return "wrong"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8803)
    ap.add_argument("--qs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.qs)]
    tally = collections.defaultdict(collections.Counter)
    with open(a.out, "w") as out:
        for row in rows:
            history, replies, routes = [], [], []
            verdict = "error"
            try:
                for turn in row["turns"]:
                    history.append({"role": "user", "content": turn})
                    reply, route = ask(a.port, history)
                    history.append({"role": "assistant", "content": reply})
                    replies.append(reply)
                    routes.append(route)
                verdict = judge(replies[-1], row["gold"], routes[-1])
            except Exception as e:  # recorded as an error, never as a decline
                replies.append(f"<<error {type(e).__name__}: {e}>>")
            tally[row["kind"]][verdict] += 1
            tally["ALL"][verdict] += 1
            out.write(json.dumps({**row, "replies": replies, "routes": routes,
                                  "verdict": verdict}) + "\n")
            out.flush()
    for kind, c in sorted(tally.items()):
        n = sum(c.values())
        print(f"{kind:8s} n={n:3d} correct={c['correct']/n:.3f} wrong={c['wrong']} "
              f"decline={c['decline']} web={c['web_fallback']} error={c['error']}")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"seconds {time.time() - t:.0f}")
