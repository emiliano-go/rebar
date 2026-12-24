<!-- description: Standing jobs: reminders and digests run on a timer, how to set them, how they run and deliver, and their per-job budget. -->

# Scheduled jobs and digests

Standing jobs are recurring or one-shot orders the organ runs on a timer: reminders and digests. They are not the applications tracker. "what jobs did I apply to" routes to the `jobs` record tool (applications with title/applied/done; `list my job applications` is the query that returns them), while standing-job phrasing ("what jobs are scheduled", "cancel the reminder") goes to the jobs model below. The two share a word and nothing else.

## Setting jobs

| Turn shape | Schedule created |
|---|---|
| `remind me to <note> at <time>` | Once, today if the time is ahead, otherwise tomorrow (the dated form accepts an explicit date). |
| `remind me to <note> daily at <time>` / `every day` | Daily at that time. |
| `remind me to <note> weekdays at <time>` | Every weekday at that time (weekends skipped). |
| `schedule a daily digest at 8am` | A morning digest job (renders existing archives; it never generates content). |
| `schedule a daily digest of <folder>` | A docs-change digest job over the named folder; the path must already exist. A bare `digest what changed in <target>` is a change summary, not a job. |

Creation is a pending change. The reply states the schedule, the per-job budget (12 runs per day, the standing-trust cap), and that every run is journaled. `confirm` activates it. Listing ("what jobs...", "my jobs") answers with the standing jobs and their descriptions, or the empty-state hint naming the two creation shapes above. Cancelling is `cancel`/`stop`/`pause`/`remove`/`delete` followed by job, digest or reminder (optionally a job id). It also asks first, and without an id it targets the last standing job.

## Running and delivering

Due jobs run through `run_due_jobs()`, driven two ways. The API runtime ticks due jobs in-process by default (`REBAR_TICK` unset or `1`; set `0` to disable). `tool_system/jobs_tick.py` runs one tick standalone for timer or cron setups.

Each run checks the daily budget first (`budget_exhausted` status when spent), then renders by kind: a reminder note, a morning digest over archives, or a docs digest reporting "no changes since the last run" when nothing moved. It journals the run and delivers under `digests/<job-id>/` in the workspace. Deterministic, budgeted, journaled: a job that cannot run within its budget says so in its journal instead of running anyway.

## Limits

- Budget is per job per day (12), checked before each run; there is no catch-up burst for missed days.
- Digests render what archives already hold; generation happens only through the normal question paths, never inside a job.
- Jobs are per-workspace state: the tick runs the controllers it can construct, and a user with no controller gets no deliveries.
