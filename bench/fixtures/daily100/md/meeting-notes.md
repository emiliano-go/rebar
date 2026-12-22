# Platform sync - 2026-12-15

Attendees: Ana, Ben, Chi, Dev.

## Decisions
- Ship the parser fix on Friday 2026-12-18; Ana owns the release note.
- Freeze non-critical changes until the incident review closes.
- The budget review moves to January; Ana has the figures.

## Action items
- [ ] Ben: add the retry cap to the ingestion job (due 2026-12-17)
- [ ] Chi: reproduce the 502 on the staging proxy
- [ ] Dev: write the postmortem for INC-204
- [ ] Ana: send the budget spreadsheet to finance

## Notes
The staging proxy restarted twice on Tuesday. Logs are in /var/log/proxy.
