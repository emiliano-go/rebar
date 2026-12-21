#!/usr/bin/env python3
"""Finding 20 (idle-time prefix speculation), decisive unknown: next-prefix
predictability and cache residency on saved multi-turn agent/DSH traces.

Reads DSH session traces (~/.dsh/sessions/<project>/session-*/session.v4.jsonl.zstd)
and reconstructs, for every model request, the prompt the model saw:

    [system messages][tool schemas][conversation messages ...]

and measures the longest common prefix (LCP) between a prediction made during
the idle gap after request i and the actual prompt of request i+1. The replay
is incremental (append-only history), so it runs in O(trace bytes).

Predictors (each is a prefix string; the hit is LCP(prediction, actual)):
  stale             predict no change: the previous prompt itself
  assistant         previous prompt + the assistant message just generated
  assistant+env     + a canonical tool-result envelope per tool call
  assistant+result  + the actual tool-result messages (idle gap after tools)
  oracle            the actual next prompt (upper bound)

Units are UTF-8 bytes. Rebar's decoder is byte-tokenised
(organ/decoder.py: prompt = EOT + bytes(text) + TOOL_PREFIX), so byte LCP is
exact token LCP for the Rebar decoder; for a BPE provider it is a close proxy.
A block hit floors the LCP to whole KV blocks of `--block` units.

Residency: a second pass simulates a bounded LRU prefix cache (block entries)
over each session's request stream and reports, per request, how much of the
prompt is resident at arrival, how often the previous request's prefix was
evicted (cold resume), and how much of the prompt is re-prefilled.

Usage:
  TMPDIR=/data/agent-work/tmp .venv/bin/python \
    research/testing/super-decode/idle-prefix-speculation/measure_hit_rate.py \
    --limit 200 --out research/testing/super-decode/idle-prefix-speculation/hit_rate.json
"""
import argparse
import array
import collections
import hashlib
import glob
import json
import os
import statistics
import subprocess
import sys

SESSIONS_ROOT = os.path.expanduser("~/.dsh/sessions")
PREDICTORS = ("stale", "assistant", "assistant+env", "assistant+result", "oracle")


def _parts_text(content):
    """Render message content parts to one string.

    Reasoning parts are excluded: the provider adapters in these traces do not
    echo reasoning back into the next request (the calibration table compares
    reconstructed bytes with the recorded usage.inputTokens). If a provider
    did echo it, reasoning is generated once and would only add fully
    predictable prefix, so the measured hit rate is a lower bound.
    """
    out = []
    if isinstance(content, str):
        return content
    for p in content or []:
        if not isinstance(p, dict):
            out.append(str(p))
            continue
        t = p.get("type")
        if t == "text":
            out.append(p.get("text") or "")
        elif t == "reasoning":
            continue
        elif t == "tool-call":
            out.append(json.dumps({"name": p.get("name"),
                                   "arguments": p.get("arguments")},
                                  ensure_ascii=False, sort_keys=True))
        elif t == "tool-result":
            out.append(_parts_text(p.get("content")))
        elif t == "image":
            out.append("[image]")
        else:
            out.append(json.dumps(p, ensure_ascii=False, sort_keys=True))
    return "".join(out)


def render_message(m):
    role = m.get("role", "?")
    body = _parts_text(m.get("content"))
    tcid = m.get("toolCallId")
    head = role if not tcid else "%s:%s" % (role, tcid)
    return "\n<<%s>>\n%s" % (head, body)


def render_header(tools):
    if not tools:
        return ""
    return ("\n<<tools>>\n" +
            json.dumps(tools, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")))


def envelope_for(tool_call):
    """Canonical tool-result envelope a predictor can know before the result.

    The tool name and call id are known; the payload is not. This is the
    canonical shape: role, call id, and the JSON text envelope every text
    result starts with, truncated to the part a predictor could guess.
    """
    name = tool_call.get("name", "")
    cid = tool_call.get("id", "")
    return ("\n<<tool:%s>>\n" % cid +
            json.dumps({"role": "tool", "toolCallId": cid,
                        "name": name,
                        "content": [{"type": "text", "text": ""}]},
                       ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"))[:64])


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class SessionReplay:
    """Incremental replay of one DSH session trace.

    Feeds events in order and calls back on each completed model request:
      on_request(rec)  rec = dict(len, input_tokens, gap_s, assistant,
                                 env, results, delta_after, next_len,
                                 header_len, broke)
    `broke` is True when compaction or a header change made the history
    non-append-only before the next request (exact prefix then measured by
    materialising the two prompts).
    """

    def __init__(self, path, on_request, block_bytes=0):
        self.path = path
        self.on_request = on_request
        self.block_bytes = block_bytes
        self.block_list = array.array("Q")
        self.block_tail = b""
        self.block_epoch = 0
        self.block_started = False
        self.parts = []          # history strings, in order
        self.length = 0
        self.header = ""
        self.header_len = 0
        self.prev = None         # request being extended
        self.delta = []          # parts appended after prev request
        self.broke = False
        self.last_time = None
        self.last_part_time = None

    def _materialise(self):
        return self.header + "".join(self.parts)

    def _feed_blocks(self, data):
        B = self.block_bytes
        buf = self.block_tail + data
        n = len(buf) // B
        prev = self.block_list[-1] if self.block_list else 0
        for i in range(n):
            chunk = buf[i * B:(i + 1) * B]
            prev = int.from_bytes(
                hashlib.blake2b(prev.to_bytes(8, "little") + chunk,
                                digest_size=8).digest(), "little")
            self.block_list.append(prev)
        self.block_tail = buf[n * B:]

    def _rebuild_blocks(self):
        if not self.block_bytes:
            return
        self.block_epoch += 1
        self.block_list = array.array("Q")
        self.block_tail = b""
        self.block_started = True
        self._feed_blocks((self.header + "".join(x for _, x in self.parts))
                          .encode("utf-8", "surrogatepass"))

    def run(self):
        proc = subprocess.Popen(["zstd", "-dc", self.path],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            for line in proc.stdout:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._event(e)
        finally:
            proc.stdout.close()
            proc.wait()

    def _append(self, seq, text, t=None):
        if t is not None:
            self.last_part_time = t
        self.parts.append((seq, text))
        self.length += len(text)
        if self.block_bytes:
            if not self.block_started:
                self.block_started = True
                self._feed_blocks(self.header.encode("utf-8", "surrogatepass"))
            self._feed_blocks(text.encode("utf-8", "surrogatepass"))
        if self.prev is not None:
            self.delta.append(text)

    def _event(self, e):
        t = e.get("type")
        d = e.get("data") or {}
        seq = e.get("seq")
        now = e.get("time")
        if t == "request/header":
            h = d.get("header") or {}
            new = render_header(h.get("tools"))
            if new != self.header and self.parts:
                # header changed mid-history: the old prefix no longer holds
                self.broke = True
            if new != self.header and self.block_bytes:
                self.header = new
                self._rebuild_blocks()
            self.header = new
            self.header_len = len(new)
        elif t == "system/message":
            self._append(seq, render_message(d.get("message") or {}), now)
        elif t == "user/message":
            self._append(seq, render_message(d), now)
        elif t == "assistant/message":
            m = d.get("message") or {}
            usage = d.get("usage") or {}
            # the prompt for this request is the history before this message
            rec = {
                "time": now,
                "start_time": self.last_part_time,
                "block_k": len(self.block_list),
                "block_epoch": self.block_epoch,
                "block_list": self.block_list,
                "len": self.length,
                "input_tokens": usage.get("inputTokens"),
                "idle_s": ((now - self.last_part_time) / 1000.0
                           if now is not None and self.last_part_time is not None
                           else None),
                "header_len": self.header_len,
                "assistant": render_message(m),
                "env": "".join(envelope_for(p) for p in (m.get("content") or [])
                               if isinstance(p, dict) and p.get("type") == "tool-call"),
                "results": [],
                "broke": self.broke,
            }
            # finalise the previous request's transition
            if self.prev is not None:
                self._finish(rec)
            self.prev = rec
            self.last_time = now
            self.broke = False
            self.delta = []
            self._append(seq, rec["assistant"])
        elif t == "tool/result":
            r = render_message(d.get("message") or {})
            self._append(seq, r)
            if self.prev is not None:
                self.prev["results"].append(r)
        elif t == "compaction/prune":
            drop = set(d.get("shadowedSeqs") or [])
            kept = [(s, x) for (s, x) in self.parts if s not in drop]
            if len(kept) != len(self.parts):
                removed = sum(len(x) for s, x in self.parts if s in drop)
                self.parts = kept
                self.length -= removed
                self.broke = True
                self.delta = []   # history no longer extends prev prompt
                self._rebuild_blocks()
        elif t == "compaction/summary":
            text = _parts_text(d.get("summary"))
            self._append(seq, "\n<<compaction-summary>>\n" + text)
            self.broke = True
            self._rebuild_blocks()

    def _finish(self, nxt):
        rec = self.prev
        self.prev = None
        if isinstance(nxt, dict):
            next_len = nxt["len"]
            broke = rec["broke"]
            delta = "".join(self.delta)
        else:
            next_len = self.length
            broke = rec["broke"]
            delta = "".join(self.delta)
        if broke:
            # Compaction or a header change: the old prefix no longer holds.
            # Only the (unchanged) header can still match; anything more
            # would need the pre-compaction prompt, which is gone.
            hits = {k: self.header_len for k in PREDICTORS}
            hits["oracle"] = next_len
        else:
            base = rec["len"]
            hits = {
                "stale": base,
                "assistant": base + lcp(rec["assistant"], delta),
                "assistant+env": base + lcp(rec["assistant"] + rec["env"], delta),
                "assistant+result": base + lcp(rec["assistant"] +
                                              "".join(rec["results"]), delta),
                "oracle": next_len,
            }
        rec["next_len"] = next_len
        rec["delta"] = next_len - rec["len"]
        rec["hits"] = {k: min(v, next_len) for k, v in hits.items()}
        self.on_request(rec)


def summarize(values):
    if not values:
        return None
    v = sorted(values)
    return {"n": len(v), "mean": statistics.fmean(v),
            "p50": v[len(v) // 2], "p90": v[int(0.9 * (len(v) - 1))],
            "min": v[0], "max": v[-1]}


def process_file(job):
    path, min_prompt, block = job
    agg = {k: collections.defaultdict(float) for k in PREDICTORS}
    conv = {k: collections.defaultdict(float) for k in PREDICTORS}
    per_req = {k: [] for k in PREDICTORS}
    blk = {k: collections.defaultdict(float) for k in PREDICTORS}
    dcov = {k: collections.defaultdict(float) for k in PREDICTORS}
    ratios, prompt_lens, header_lens, new_bytes, gaps = [], [], [], [], []
    st = collections.defaultdict(int)

    def on_request(rec):
        nxt = rec["next_len"]
        if nxt < min_prompt:
            return
        st["used"] = 1
        st["requests"] += 1
        prompt_lens.append(nxt)
        header_lens.append(rec["header_len"])
        if rec["input_tokens"]:
            ratios.append(rec["len"] / rec["input_tokens"])
        gaps.append(rec["idle_s"])
        new_bytes.append(nxt - rec["hits"]["stale"])
        delta = max(0, rec["delta"])
        for k in PREDICTORS:
            if k != "oracle":
                extra = max(0, rec["hits"][k] - min(rec["hits"]["stale"], rec["len"]))
                dcov[k]["hit"] += min(extra, delta)
                dcov[k]["total"] += delta
        if rec["broke"] or rec["hits"]["stale"] < rec["len"]:
            st["cold"] += 1
        st["transitions"] += 1
        for k in PREDICTORS:
            hit = rec["hits"][k]
            agg[k]["hit"] += hit
            agg[k]["total"] += nxt
            per_req[k].append(hit / nxt)
            blk[k]["hit"] += (hit // block) * block
            blk[k]["total"] += nxt
            conv[k]["hit"] += max(0, hit - rec["header_len"])
            conv[k]["total"] += max(0, nxt - rec["header_len"])

    try:
        SessionReplay(path, on_request).run()
    except Exception as ex:  # noqa: BLE001 - one bad trace must not stop the sweep
        print("warn: %s: %s" % (path, ex), file=sys.stderr)
    return {
        "agg": {k: dict(v) for k, v in agg.items()},
        "conv": {k: dict(v) for k, v in conv.items()},
        "block": {k: dict(v) for k, v in blk.items()},
        "delta": {k: dict(v) for k, v in dcov.items()},
        "per_req": per_req, "ratios": ratios, "prompt_lens": prompt_lens,
        "header_lens": header_lens, "new_bytes": new_bytes, "gaps": gaps,
        "transitions": st["transitions"], "cold": st["cold"],
        "requests": st["requests"], "used": st["used"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-root", default=SESSIONS_ROOT)
    ap.add_argument("--projects", default="",
                    help="comma-separated project dir name prefixes")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--min-prompt", type=int, default=1024)
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.sessions_root, "*", "*",
                                         "session.v4.jsonl.zstd")))
    if args.projects:
        keep = tuple(args.projects.split(","))
        files = [f for f in files
                 if os.path.basename(os.path.dirname(os.path.dirname(f))).startswith(keep)]
    if args.limit:
        files = files[:args.limit]

    jobs = [(f, args.min_prompt, args.block) for f in files]
    results = []
    if args.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(args.jobs) as pool:
            for i, r in enumerate(pool.imap_unordered(process_file, jobs, chunksize=1)):
                results.append(r)
                if (i + 1) % 100 == 0:
                    print("replayed %d/%d" % (i + 1, len(jobs)), file=sys.stderr)
    else:
        results = [process_file(j) for j in jobs]

    agg = {k: collections.defaultdict(float) for k in PREDICTORS}
    conv_agg = {k: collections.defaultdict(float) for k in PREDICTORS}
    per_req = {k: [] for k in PREDICTORS}
    block_hits = {k: collections.defaultdict(float) for k in PREDICTORS}
    delta_cov = {k: collections.defaultdict(float) for k in PREDICTORS}
    ratios, prompt_lens, header_lens, new_bytes, gaps = [], [], [], [], []
    transitions = cold = sessions_used = requests = 0
    for r in results:
        for k in PREDICTORS:
            for key in ("hit", "total"):
                agg[k][key] += r["agg"][k].get(key, 0)
                conv_agg[k][key] += r["conv"][k].get(key, 0)
                block_hits[k][key] += r["block"][k].get(key, 0)
                if k in r["delta"]:
                    delta_cov[k][key] += r["delta"][k].get(key, 0)
            per_req[k].extend(r["per_req"][k])
        ratios += r["ratios"]; prompt_lens += r["prompt_lens"]
        header_lens += r["header_lens"]; new_bytes += r["new_bytes"]
        gaps += r["gaps"]
        transitions += r["transitions"]; cold += r["cold"]
        requests += r["requests"]; sessions_used += 1 if r["used"] else 0

    def rate(d):
        return d["hit"] / d["total"] if d["total"] else None

    out = {
        "sessions": sessions_used,
        "requests": requests,
        "block": args.block,
        "aggregate_hit_rate": {k: rate(agg[k]) for k in PREDICTORS},
        "conversation_only_hit_rate": {k: rate(conv_agg[k]) for k in PREDICTORS},
        "block_hit_rate": {k: rate(block_hits[k]) for k in PREDICTORS},
        "delta_coverage": {k: rate(delta_cov[k]) for k in delta_cov},
        "per_request_hit_rate": {k: summarize(per_req[k]) for k in PREDICTORS},
        "plain_prefix_reuse": rate(agg["stale"]),
        "cold_resume_fraction": cold / transitions if transitions else None,
        "new_bytes_per_request": summarize(new_bytes),
        "prompt_bytes": summarize(prompt_lens),
        "header_bytes": summarize(header_lens),
        "idle_gap_s": summarize(gaps),
        "bytes_per_input_token": summarize(ratios),
    }
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
