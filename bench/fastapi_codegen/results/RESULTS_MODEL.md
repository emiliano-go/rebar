# FastAPI code generation through rebar-code

Date: 2026-12-22 21:52:56

FastAPI checkout: `/var/tmp/lc_fa_0omgd1ep`
FastAPI venv: `/tmp/fa_probe_venv/bin/python`
rebar-code: `/home/eclipse/Documents/GitHub/rebar-code`
Model dir: `/data/ornith-byte`

| arm | n | measured | file parse | FastAPI test pass | shapes | shape parse | structure | slots | empty | unchanged | s mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| genhead | 12 | 12 | 2 | 0 | 18 | 5 | 0 | 30 | 30 | 0 | - |
| mcp | 12 | 5 | 0 | 0 | 5 | 4 | 0 | 6 | 2 | 0 | 5.26 |
| raw | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.49 |
| hybrid | 12 | 12 | 3 | 3 | 10 | 9 | 0 | 12 | 4 | 0 | - |
| copyfill | 12 | 12 | 3 | 3 | 10 | 9 | 0 | 12 | 4 | 0 | - |
| copy | 12 | 12 | 12 | 1 | - | - | - | - | - | - | - |
| identity | 12 | 12 | 12 | 1 | - | - | - | - | - | - | - |

## Hot path (per decode step, CPU)

| component | mean ms | p50 ms | share |
|---|---:|---:|---:|
| model | 46.07 | 45.67 | 99.0% |
| retrieve | 0.26 | 0.25 | 0.6% |
| gate | 0.19 | 0.17 | 0.4% |
| argmax | 0.03 | 0.03 | 0.1% |

## Task rows

### genhead

- `get_items` test=fail assembled module does not parse
- `get_required_query` test=fail assembled module does not parse
- `post_item` test=fail 6 failed, 10 passed in 3.35s
- `post_embedded` test=fail 4 failed, 2 passed in 1.72s
- `path_param` test=fail assembled module does not parse
- `path_enum` test=fail assembled module does not parse
- `header_param` test=fail assembled module does not parse
- `error_http` test=fail assembled module does not parse
- `error_custom` test=fail assembled module does not parse
- `update_exclude` test=fail assembled module does not parse
- `update_dict` test=fail assembled module does not parse
- `security_key` test=fail assembled module does not parse

### mcp

- `get_items` test=fail assembled module does not parse
- `get_required_query` test=fail assembled module does not parse
- `post_item` test=error RebarCodeError: code_generate failed: ValueError: bytes must be in range(0, 256)
- `post_embedded` test=error RebarCodeError: code_generate failed: ValueError: bytes must be in range(0, 256)
- `path_param` test=fail assembled module does not parse
- `path_enum` test=fail assembled module does not parse
- `header_param` test=fail assembled module does not parse
- `error_http` test=error RebarCodeError: code_generate failed: ValueError: bytes must be in range(0, 256)
- `error_custom` test=error RebarCodeError: code_generate failed: ValueError: bytes must be in range(0, 256)
- `update_exclude` test=error RebarCodeError: code_generate failed: ValueError: bytes must be in range(0, 256)
- `update_dict` test=error RebarCodeError: code_generate failed: ValueError: bytes must be in range(0, 256)
- `security_key` test=error RebarCodeError: code_generate failed: ValueError: bytes must be in range(0, 256)

### raw

- `get_items` test=fail no parseable Python in output
- `get_required_query` test=fail no parseable Python in output
- `post_item` test=fail no parseable Python in output
- `post_embedded` test=fail no parseable Python in output
- `path_param` test=fail no parseable Python in output
- `path_enum` test=fail no parseable Python in output
- `header_param` test=fail no parseable Python in output
- `error_http` test=fail no parseable Python in output
- `error_custom` test=fail no parseable Python in output
- `update_exclude` test=fail no parseable Python in output
- `update_dict` test=fail no parseable Python in output
- `security_key` test=fail no parseable Python in output

### hybrid

- `get_items` test=fail assembled module does not parse
- `get_required_query` test=fail assembled module does not parse
- `post_item` test=pass 16 passed in 1.84s
- `post_embedded` test=pass 6 passed in 0.89s
- `path_param` test=fail assembled module does not parse
- `path_enum` test=fail assembled module does not parse
- `header_param` test=fail assembled module does not parse
- `error_http` test=fail assembled module does not parse
- `error_custom` test=fail assembled module does not parse
- `update_exclude` test=fail assembled module does not parse
- `update_dict` test=fail assembled module does not parse
- `security_key` test=pass 8 passed in 1.07s

### copyfill

- `get_items` test=fail assembled module does not parse
- `get_required_query` test=fail assembled module does not parse
- `post_item` test=pass 16 passed in 0.86s
- `post_embedded` test=pass 6 passed in 0.87s
- `path_param` test=fail assembled module does not parse
- `path_enum` test=fail assembled module does not parse
- `header_param` test=fail assembled module does not parse
- `error_http` test=fail assembled module does not parse
- `error_custom` test=fail assembled module does not parse
- `update_exclude` test=fail assembled module does not parse
- `update_dict` test=fail assembled module does not parse
- `security_key` test=pass 8 passed in 1.27s

### copy

- `get_items` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `get_required_query` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `post_item` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `post_embedded` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `path_param` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `path_enum` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `header_param` test=fail 4 failed, 4 passed, 1 error in 1.13s
- `error_http` test=fail 2 failed, 2 passed in 1.30s
- `error_custom` test=fail 2 failed, 2 passed in 1.15s
- `update_exclude` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `update_dict` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `security_key` test=pass 8 passed in 1.12s

### identity

- `get_items` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `get_required_query` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `post_item` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `post_embedded` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `path_param` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `path_enum` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `header_param` test=fail 4 failed, 4 passed, 1 error in 1.27s
- `error_http` test=fail 2 failed, 2 passed in 1.15s
- `error_custom` test=fail 2 failed, 2 passed in 1.18s
- `update_exclude` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `update_dict` test=fail ──────────────────────────────── Fix snapshots ─────────────────────────────────
- `security_key` test=pass 8 passed in 1.02s
