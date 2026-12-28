"""Compatibility shim: the implementation lives in the render_* modules."""
from render_records import (_voice, _money_text, _currencies, _unstated, _sum_text, _average_text, _value_text, _cell, _engine_label, _record_view, _kv_table, _fact_table, _record_table, _head_body)  # noqa: F401
from render_answer import (_render_b0, _render_b1, _HELP_HEADS, _render_b2, _render_b3, _render_b4, _render_b5, _render_b6, _render_b7, _render_b8, _render_b9, _render_b10, _code_source_note, _render_b11, _render_b12, _render_b13, _render_b14, _render_b15, _render_b16, _render_b17, _render_b18, _EXT_REVIEW_HEAD, _EXT_REVIEW_NA, _review_markdown, _render_b19, _render_b20, _render_b21, _CONFIRM_HEADS, _CONFIRM_HEADS_GENERIC, _CONFIRM_REPLIES, _render_b22, _INTERNAL_DETAIL, _ACTION_WORD, _customer_detail, _supported_verbs, _singular, _a, _refusal_case, _REFUSAL_LEADS, _OFF_DOMAIN, _OFF_DOMAIN_NEXT, _UNSUPPORTED_ACTION, _UNSUPPORTED_NEXT, _NO_RECORD, _NO_RECORD_SUBJECT, _NO_RECORD_NEXT, _UNKNOWN_SUBJECT, _UNKNOWN, _UNKNOWN_NEXT, _render_b23, _WEB_HEADS, _WEB_RESORT_HEADS, _WEB_NOTES, _render_b24)  # noqa: F401
from render_docs import (_render_pr, _render_docs, _render_parts)  # noqa: F401
from render_extra import (_SUM_LEADS, _COUNT_LEADS, _AVERAGE_LEADS, _GROUP_HEADS, _COMPARE_HEADS, _EXTREME_HEADS, _PAST_LEADS, _EMPTY_SUM, _EMPTY_COUNT, _CREATE_FACT, _CREATE_FACT_NAMED, _CREATE_KV, _CREATE_MANY, _DUPLICATE_LEADS, _EDIT_VALUE, _DELETE_VALUE, _EDIT_REC, _DELETE_REC, _MARK_REC, _render_done)  # noqa: F401

__all__ = ['_render_b0', '_render_b1', '_render_b2', '_render_b3',
           '_render_b4', '_render_b5', '_render_b6', '_render_b7',
           '_render_b8', '_render_b9', '_render_b10', '_render_b11',
           '_render_b12', '_render_b13', '_render_b14', '_render_b15',
           '_render_b16', '_render_b17', '_render_b18', '_render_b19',
           '_render_b20', '_render_b21', '_render_b22', '_render_b23',
           '_render_b24', '_render_pr', '_render_docs', '_render_done',
           '_render_parts']
