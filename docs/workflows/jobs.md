# Scheduled jobs and digests

Standing jobs are recurring or one-shot orders the organ runs on a timer: reminders and digests. They are not the applications tracker: "what jobs did I apply to" is the `jobs` record tool (applications with title/applied/done), while standing-job phrasing ("what jobs are scheduled", "cancel the reminder") goes to the jobs model below. The two share a word and nothing else.

## Setting jobs

| Turn shape | Schedule created |
|---|---|
| `remind me to <note> at <time>` | Once, today if the time is ahead, otherwise tomorrow (the dated form accepts an explicit date). |
| `remind me to <note> daily at <time>` / `every day` | Daily at that time. |
| `remind me to <note> weekdays at <time>` | Weekly on weekdays, rolling to the next occurrence strictly after now. |
| `schedule a daily digest at 8am` | A morning digest job (renders existing archives; it never generates content). |
| `digest what changed in <target>` | A docs-change digest job over the named target. |

Creation replies state the schedule, the per-job budget (12 runs per day, the standing-trust cap), and that every run is journaled. Listing ("what jobs...", "my jobs") answers with the standing jobs and their descriptions, or the empty-state hint naming the two creation shapes above. Cancelling uses the cancel/stop/pause/remove/delete phrasing over job, digest, or reminder.

## Running and delivering

Due jobs run through `run_due_jobs()`, driven two ways: the API runtime ticks due jobs in-process by default (`REBAR_TICK` unset or `1`; set `0` to disable), and `tool_system/jobs_tick.py` runs one tick standalone for timer or cron setups. Each run checks the daily budget first (`budget_exhausted` status when spent), renders by kind (reminder note, morning digest over archives, or docs digest reporting "no changes since the last run" when nothing moved), journals the run, and delivers under `digests/<job-id>/` in the workspace. Deterministic, budgeted, journaled: a job that cannot run within its budget says so in its journal instead of running anyway.

## Limits

- Budget is per job per day (12), checked before each run; there is no catch-up burst for missed days.
- Digests render what archives already hold; generation happens only through the normal question paths, never inside a job.
- Jobs are per-workspace state: the tick runs the controllers it can construct, and a user with no controller gets no deliveries.
