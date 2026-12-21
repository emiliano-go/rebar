"""Diagnostic: does the intent-trained head transfer to BFCL under the schema grammar?"""
import json
import torch
import common as C
import schema_span as S
from span_head import PTR, TPL, BYTE, SpanHead, row_arrays
from schema_bench import build_rows

HEAD = "/data/agent-work/tmp/schemaspan_head.pt"
HID = "/data/agent-work/tmp/schemaspan_bench_bfcl20.pt"

def main():
    all_targets = [r["target"] for r in C.read_jsonl(C.INTENT_DIR + "/train.jsonl")]
    entries, _ = C.build_template_entries(all_targets)
    tset, tids = set(entries), C.template_ids(entries)
    rows = build_rows()
    _ex, hid = C.load_cached(HID)
    head = SpanHead(hid[0]["h"].shape[1], len(entries))
    head.load_state_dict(torch.load(HEAD, map_location="cpu")); head.eval()
    ptr_n = ptr1 = ptr5 = 0
    type_ok = type_n = 0
    len_ok = len_n = 0
    pos_ok = pos_n = 0
    with torch.no_grad():
        for row, h in zip(rows, hid):
            a = row_arrays(row, h, tset, tids)
            ptr, typ, ln, tpl = head(a["h"][a["qpos"]], a["h"][1:a["prompt_end"]],
                                    torch.arange(len(entries)))
            pred_t = typ.argmax(-1)
            oracle = S.parse_optimal(a["target"], C.align_target_to_prompt(
                bytes(row["text"], "utf-8"), a["target"]), S.schema_literals(row["instance"], 2))
            kind = [None] * len(a["target"])
            for name, st, l, _src in oracle:
                kind[st] = {"ptr": PTR, "tpl": TPL, "byte": BYTE}[name]
            for r in range(len(a["target"])):
                if kind[r] is not None:
                    type_ok += int(int(pred_t[r]) == kind[r]); type_n += 1
                s = int(a["src_lab"][r])
                if s < 0:
                    continue
                rank = ptr[r].argsort(descending=True)
                hit = (rank == s)
                ptr1 += int(hit[:1].any()); ptr5 += int(hit[:5].any()); ptr_n += 1
            lm = a["len_lab"] >= 0
            if bool(lm.any()):
                len_ok += int((ln[lm].argmax(-1) == a["len_lab"][lm]).sum()); len_n += int(lm.sum())
    print(json.dumps({"pointer_n": ptr_n, "pointer_top1": ptr1 / max(1, ptr_n),
                      "pointer_top5": ptr5 / max(1, ptr_n),
                      "chance": 1 / (len(bytes(rows[0]["text"], "utf-8"))),
                      "type_acc": type_ok / max(1, type_n), "type_n": type_n,
                      "length_acc": len_ok / max(1, len_n), "length_n": len_n}, indent=1))

if __name__ == "__main__":
    main()
