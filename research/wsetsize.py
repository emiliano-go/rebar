"""How many bytes does a realistic agentic working set actually take?

The window is sized in bytes, so the target window should come from the assembled
context a real task needs, not from a round number. These are deliberately
conservative, stripped-down versions of the two task families in question.
"""
CASES = {
 "sec triage (1 finding)": """GOAL: decide whether CVE-2024-3094 is exploitable in this build.
STATE: checked version 5.6.1 (vulnerable range), no patches applied.
EVIDENCE: src/liblzma/common/stream_decoder.c calls lzma_stream_decoder(); build links
  system liblzma 5.6.1; no ifunc resolver present in the binary.
SUSPECT: the ifunc path is what carried the backdoor; absence suggests not affected.
NEXT: verify symbols with nm, then check the build flag --disable-ifunc.
""",
 "sec triage (multi-finding)": """GOAL: produce an exposure report for the audit.
STATE: 4 findings open; F1 confirmed, F2 suspected, F3-F4 unchecked.
F1: unpatched OpenSSL 3.0.1 in the edge proxy; TLS 1.3 only; no client certs.
F2: debug endpoint /_debug/env exposed internally; returns os.environ.
F3: S3 bucket policy allows GetObject to *.
F4: CI runner uses a long-lived token.
EVIDENCE (F1): proxy terminates TLS at the edge; certs rotate every 90 days.
EVIDENCE (F2): nginx location /_debug/ returns 200 from 10.0.0.0/8 only.
NEXT: confirm F3 with an unauthenticated GET from an external host.
""",
 "library question (one API)": """QUESTION: does this library retry on 429, and with what backoff?
EVIDENCE: client.py:142 `for attempt in range(self.max_retries)`; client.py:150
  `if resp.status_code in RETRY_CODES:`; client.py:151 `time.sleep(2 ** attempt)`;
  RETRY_CODES = {429, 500, 502, 503, 504}; default max_retries=3.
""",
 "library question (call chain)": """QUESTION: where does the request body get encoded?
EVIDENCE: api.py:88 -> transport.send() -> transport.py:41 -> _encode_json()
  -> transport.py:57 json.dumps(body, separators=(",", ":")).encode("utf-8")
  -> transport.py:58 sets Content-Length; no compression path on this branch.
NOTE: compression only applies when body > 1024 bytes AND gzip=True.
""",
}
for name, text in CASES.items():
    b = len(text.encode())
    print(f"{name:32s} {b:5d} bytes   ~{b/5.5:5.0f} words")
