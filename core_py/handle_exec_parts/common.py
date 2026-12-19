"""Handle execution: routing, extraction, create and query dispatch
(ToolCtl mixin)."""
import json
import os
import re
import time
from core_py.shared import (CAP_STOP, CREATE_VERBS, DELETE_VERBS,
                     EDIT_VERBS, HOSTILE_RE, LEARN_CREATE_RE, LEARN_STOP,
                     LEARN_WITH_RE, NONAME_GEN, PUT_OFF_RE, QUERY_VERBS,
                     REQ_FIELDS, RE_MONEY, SECRET_RE, SECRET_SHAPE_RE, DATE_WORDS,
                     _question_shape,
                     TAKE_OFF_RE, UNSUPPORTED, _date_words, _has_word,
                     _noun_rx, _owned_lesson, _verb_hit, _verb_positions,
                     _vocabulary, _without_date, aggregate_plan, COMPARE_Q,
                     could_be_a_slip, group_rows, misspells_the_store,
                     names_the_store, possessive_tail, qualifier_word,
                     row_noun, slip_readings, subject_word, topic_text)
from core_py.handle_core import _TURN_TLS
from core_py.spec_evidence import call_grounded
from core_py.extraction_values import list_chunks
from core_py import memory_gate
