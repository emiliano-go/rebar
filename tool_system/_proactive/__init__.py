"""Implementation package for the compatibility shim."""
from .storage import FEEDBACK_MAX, QUIET_DEFAULTS, QUIET_HOURS_KEY, RETRY_BASE_SECONDS, RETRY_MAX_SECONDS, RUN_STALE_SECONDS, STATE_NAME, STORE_LOCK_NAME, TASKS_MAX, TASKS_NAME, TRIGGERS_MAX, _JOB_STORES, _JOB_STORES_LOCK, _JOB_STORES_MAX, _SENSITIVE_PATTERNS, _STORE_DEPTH, _STORE_RLOCK, _clock_minutes, _default_store, _enqueue_task_job, _job_action, _job_quotas, _jobs, _load_state, _load_store, _mutate_store, _safe_text, _save_state, _save_store, _settings, _state_path, _store_lock, _store_path, _task_job_key, _task_slot, _task_triggers, _tick_lock, _trigger_last, _worker_id, _zone, in_quiet_hours, quiet_hours, quiet_window_end  # noqa: F401
from .detection import _append_notification, _apply_pipeline_outcome, _candidate, _deliver_outbox, _fingerprint, _match_conditions, _mode, _now_iso, _occurrences, _parse_dt, _pattern_id, _retry_at, _task_trigger_due, _update_state, add_notification, approve, cards, detect, schedule_pipeline  # noqa: F401
from .runtime import _RUN_CONTEXT, _category_muted, _count_run, _daily_budget, _find_task, _hidden_by_feedback, _mark_trigger_ran, _parse_local_dt, _recipe_is_read_only, _recipe_needs_approval, _recipe_steps, _result_digest, _run_context, _run_task_recipe, _running_fresh, _running_lease_lost, _safe_run_task_recipe, _seed_trigger_last, _task_pipeline, _usage_day, _usage_today, brief, notifications, reasoning_turn  # noqa: F401
from .outcomes import _append_history, _apply_pending_jobs, _apply_task_outcome, _apply_task_result, _task_outbox, _tick_tasks  # noqa: F401
from .tick import _initial_fingerprint, _initial_fingerprints, _normalize_recipe, _tick_locked, _validate_trigger, _validate_triggers, save_task, tick, validate_quiet_hours  # noqa: F401
from .api import acknowledge_notifications, approve_task, cancel_task, delete_task, feedback_state, list_tasks, mark_notifications_read, record_feedback, record_job_runs, run_task_now, set_task_enabled, task_view, task_views, validate_daily_budget  # noqa: F401

__all__ = ['FEEDBACK_MAX', 'QUIET_DEFAULTS', 'QUIET_HOURS_KEY', 'RETRY_BASE_SECONDS', 'RETRY_MAX_SECONDS', 'RUN_STALE_SECONDS', 'STATE_NAME', 'STORE_LOCK_NAME', 'TASKS_MAX', 'TASKS_NAME', 'TRIGGERS_MAX', '_JOB_STORES', '_JOB_STORES_LOCK', '_JOB_STORES_MAX', '_RUN_CONTEXT', '_SENSITIVE_PATTERNS', '_STORE_DEPTH', '_STORE_RLOCK', '_append_history', '_append_notification', '_apply_pending_jobs', '_apply_pipeline_outcome', '_apply_task_outcome', '_apply_task_result', '_candidate', '_category_muted', '_clock_minutes', '_count_run', '_daily_budget', '_default_store', '_deliver_outbox', '_enqueue_task_job', '_find_task', '_fingerprint', '_hidden_by_feedback', '_initial_fingerprint', '_initial_fingerprints', '_job_action', '_job_quotas', '_jobs', '_load_state', '_load_store', '_mark_trigger_ran', '_match_conditions', '_mode', '_mutate_store', '_normalize_recipe', '_now_iso', '_occurrences', '_parse_dt', '_parse_local_dt', '_pattern_id', '_recipe_is_read_only', '_recipe_needs_approval', '_recipe_steps', '_result_digest', '_retry_at', '_run_context', '_run_task_recipe', '_running_fresh', '_running_lease_lost', '_safe_run_task_recipe', '_safe_text', '_save_state', '_save_store', '_seed_trigger_last', '_settings', '_state_path', '_store_lock', '_store_path', '_task_job_key', '_task_outbox', '_task_pipeline', '_task_slot', '_task_trigger_due', '_task_triggers', '_tick_lock', '_tick_locked', '_tick_tasks', '_trigger_last', '_update_state', '_usage_day', '_usage_today', '_validate_trigger', '_validate_triggers', '_worker_id', '_zone', 'acknowledge_notifications', 'add_notification', 'approve', 'approve_task', 'brief', 'cancel_task', 'cards', 'delete_task', 'detect', 'feedback_state', 'in_quiet_hours', 'list_tasks', 'mark_notifications_read', 'notifications', 'quiet_hours', 'quiet_window_end', 'reasoning_turn', 'record_feedback', 'record_job_runs', 'run_task_now', 'save_task', 'schedule_pipeline', 'set_task_enabled', 'task_view', 'task_views', 'tick', 'validate_daily_budget', 'validate_quiet_hours']


def _build_owners():
    import sys
    owners = {}
    for modname, mod in list(sys.modules.items()):
        if modname.startswith(__name__ + "."):
            for name in vars(mod):
                if name in __all__:
                    owners.setdefault(name, []).append(mod)
    return owners


_OWNERS = _build_owners()
del _build_owners
