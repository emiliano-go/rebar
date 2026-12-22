# Changelog

## 2.4.0 - 2026-12-10
- Parser: handle trailing commas in JSONL import.
- Retry: exponential backoff with a 30 s cap.
- Fix: session cache no longer grows without bound.
- Docs: new troubleshooting page for 502 errors.

## 2.3.1 - 2026-11-28
- Fix: crash when a PDF has no text layer.
- Performance: 18% faster archive lookup.

## 2.3.0 - 2026-11-14
- Added the folder watcher.
- Added PDF, DOCX and XLSX extractors.
- Removed the legacy JSON archive migration.
