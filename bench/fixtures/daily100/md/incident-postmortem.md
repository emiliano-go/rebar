# INC-204 - ingestion 502s on staging

**Status:** review open  **Severity:** SEV-2  **Owner:** Dev

## Summary
On 2026-12-12 between 09:14 and 10:02 UTC, 37 ingestion requests to the
staging proxy failed with HTTP 502. No customer data is lost; the queue
held and drained after the proxy was restarted.

## Timeline
- 09:14 - The proxy process restarted (OOM kill, 1.8 GB RSS).
- 09:20 - 502 rate alert fired; on-call acknowledged.
- 09:48 - The proxy was restarted with a 2 GB limit.
- 10:02 - The queue drained; error rate back to zero.

## Root cause
The upload buffer kept every completed request body until the process
exited. A batch of large PDFs pushed RSS past the container limit and the
kernel killed the proxy.

## Action items
- Cap the upload buffer at 64 MB (Ben, 2026-12-17).
- Add an RSS alert at 1.2 GB (Chi).
- Load-test with 200 MB of PDFs before the next release (Dev).
