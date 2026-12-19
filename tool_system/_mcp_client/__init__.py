"""Implementation package for the compatibility shim."""
from .primitives import CANON, CUE, DATE_HINT, EMAIL, FIELD_CUES, GLOB, GLOB_HINT, MONEY_HINT, NUM_HINT, PATHISH, QUOTED, REPOISH, RE_MONEY, RE_MONEY_BARE, RE_NUM, STOP, SYNONYM_GROUPS, TIME_HINT, TRAIL, URL, _EGRESS_RE, _SECRET_ARTIFACT_RE, _SECRET_REVEAL_RE, _canon, _fn, _hit, _split_words, _stem, _stem_tokens, _tokens, _word, secret_turn_gate  # noqa: F401
from .policy import BUILTIN_PROFILES, DEFAULT_ALLOW, DESTRUCTIVE_WORDS, MUTATING_ARGS, MUTATING_WORDS, PROSE_WEAK_WORDS, READ_ONLY_WORDS, SENSITIVE_WORDS, SQL_WRITE_WORDS, WRITE_ONLY_ARGS, _CONFUSABLES, _desc_words, _harmless, _meta_text, _profile_spec, _reads_only, _screen_text, _settings, _sql_read_only, _word_set, _words, _writes_by_schema, allowed, explicit_tool_context, profile_permit, profiles, read_allow, read_harmless, set_profile, tool_risk  # noqa: F401
from .ranking import SQL_START, _CATALOGUE, _CAT_LIB, _CAT_LIB_TRIED, _Catalogue, _EXPANSIONS, _EXP_TRIED, _FUZZY_DICE_MIN, _NEVER_URL_ARGS, _PATH_ARG_HINT, _RERANKER, _RERANKER_TRIED, _SEMANTIC_ALPHA, _URL_ARG_HINT, _apply_reranker, _catalogue_lib, _catalogue_on, _core_lib, _dice, _field_tokens, _fingerprint, _finish_ranked, _is_sql_arg, _load_expansions, _load_reranker, _name_coverage, _name_coverage_ratio, _name_hits, _prepare_entry, _rerank_features, _score, _shape_evidence, _shortlist_legacy, _trigrams  # noqa: F401
from .discovery import _capability_ok, discover, search_tools, shortlist  # noqa: F401
from .binding import _CODE_ARG_RE, _CODE_RUN_RE, _PATH_ARG_RE, _RECIPIENT_ARGS, _after, _approved_defaults, _bool, _code_span, _email_span, _extract_python, _is_code_arg, _is_email_arg, _is_path_arg, _last_tool_message, _money, _path_span, _phrase, _previous_results, _repair_typed_spans, _result_text, _sql_span, _typed_string_span, bind_arguments, extract  # noqa: F401
from .host import _ENTITY_PARAMS, _bind_alternative, _bind_call, _drop_duplicate_paths, _drop_optional_invalid, _drop_repeated_list, _host_drive, _host_execute, _host_for, _label_entity, _make_call, _repair_entities, _summarise, request_semantic_update, semantic_tools  # noqa: F401
from .turn import turn  # noqa: F401

__all__ = ['BUILTIN_PROFILES', 'CANON', 'CUE', 'DATE_HINT', 'DEFAULT_ALLOW', 'DESTRUCTIVE_WORDS', 'EMAIL', 'FIELD_CUES', 'GLOB', 'GLOB_HINT', 'MONEY_HINT', 'MUTATING_ARGS', 'MUTATING_WORDS', 'NUM_HINT', 'PATHISH', 'PROSE_WEAK_WORDS', 'QUOTED', 'READ_ONLY_WORDS', 'REPOISH', 'RE_MONEY', 'RE_MONEY_BARE', 'RE_NUM', 'SENSITIVE_WORDS', 'SQL_START', 'SQL_WRITE_WORDS', 'STOP', 'SYNONYM_GROUPS', 'TIME_HINT', 'TRAIL', 'URL', 'WRITE_ONLY_ARGS', '_CATALOGUE', '_CAT_LIB', '_CAT_LIB_TRIED', '_CODE_ARG_RE', '_CODE_RUN_RE', '_CONFUSABLES', '_Catalogue', '_EGRESS_RE', '_ENTITY_PARAMS', '_EXPANSIONS', '_EXP_TRIED', '_FUZZY_DICE_MIN', '_NEVER_URL_ARGS', '_PATH_ARG_HINT', '_PATH_ARG_RE', '_RECIPIENT_ARGS', '_RERANKER', '_RERANKER_TRIED', '_SECRET_ARTIFACT_RE', '_SECRET_REVEAL_RE', '_SEMANTIC_ALPHA', '_URL_ARG_HINT', '_after', '_apply_reranker', '_approved_defaults', '_bind_alternative', '_bind_call', '_bool', '_canon', '_capability_ok', '_catalogue_lib', '_catalogue_on', '_code_span', '_core_lib', '_desc_words', '_dice', '_drop_duplicate_paths', '_drop_optional_invalid', '_drop_repeated_list', '_email_span', '_extract_python', '_field_tokens', '_fingerprint', '_finish_ranked', '_fn', '_harmless', '_hit', '_host_drive', '_host_execute', '_host_for', '_is_code_arg', '_is_email_arg', '_is_path_arg', '_is_sql_arg', '_label_entity', '_last_tool_message', '_load_expansions', '_load_reranker', '_make_call', '_meta_text', '_money', '_name_coverage', '_name_coverage_ratio', '_name_hits', '_path_span', '_phrase', '_prepare_entry', '_previous_results', '_profile_spec', '_reads_only', '_repair_entities', '_repair_typed_spans', '_rerank_features', '_result_text', '_score', '_screen_text', '_settings', '_shape_evidence', '_shortlist_legacy', '_split_words', '_sql_read_only', '_sql_span', '_stem', '_stem_tokens', '_summarise', '_tokens', '_trigrams', '_typed_string_span', '_word', '_word_set', '_words', '_writes_by_schema', 'allowed', 'bind_arguments', 'discover', 'explicit_tool_context', 'extract', 'profile_permit', 'profiles', 'read_allow', 'read_harmless', 'request_semantic_update', 'search_tools', 'secret_turn_gate', 'semantic_tools', 'set_profile', 'shortlist', 'tool_risk', 'turn']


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
