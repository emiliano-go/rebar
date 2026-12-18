"""The PAIR battery: the frozen gate for the knowledge
join's pair scorer (B3).

Each item is a (document span, user record) pair labelled related /
unrelated. Three classes:
  pos   - same subject, disjoint vocabulary ("the guest wireless network"
          vs record "wifi = net5"): the lexical stage cannot see these;
          this is exactly the recall gap the trained scorer must close.
  neg   - different subjects, no vocabulary bridge (easy negatives).
  trap  - a shared content word but different subjects ("the office park
          has a fountain" vs "parking = 25 dollars"): the scorer must
          NOT join these; zero wrong joins is the hard gate.

The lexical scorer here mirrors the stage-1 join rule (content-stem
overlap, JOIN_STOP-filtered) so its numbers are the honest baseline.
Frozen at generation time; the scorer never regenerates the battery.
"""
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebartools.tool_ctl as tool_ctl  # noqa: E402

BATTERY = os.path.join(HERE, "pair_battery.json")
RESULTS = os.path.join(HERE, "pair_results.json")

# (doc sentence, record title, record value) - same subject, disjoint vocab
POSITIVE = [
    ("The guest wireless network is called acme-guest.", "wifi", "net5"),
    ("Visitors should join the ssid named visitor-access.", "wifi", "net5"),
    ("Dra. Rodriguez sees patients at the dental clinic on Mondays.",
     "dentist", "Dra. Lopez"),
    ("The tooth doctor recommends flossing twice a day.", "dentist",
     "Dra. Lopez"),
    ("The vehicle must be parked in the basement garage, level -2.",
     "car", "a blue 2014 golf"),
    ("My automobile insurance renews every March.", "car",
     "a blue 2014 golf"),
    ("The fitness center is open until 10pm on weekdays.", "gym",
     "Fitness One"),
    ("Cardio equipment is on the second floor of the sports club.",
     "gym", "Fitness One"),
    ("Financial services are handled at headquarters, not in branch offices.",
     "bank", "Santander"),
    ("Salary payments arrive via the institution's transfer system.",
     "bank", "Santander"),
    ("The animal clinic treats dogs and cats on weekends.", "vet",
     "Dr. Paws"),
    ("Bring the puppy to the pet physician for its shots.", "vet",
     "Dr. Paws"),
    ("The pipe fitting under the sink was repaired last week.", "plumber",
     "Sr. Garcia"),
    ("Water pressure issues need a pipe professional, not a handyman.",
     "plumber", "Sr. Garcia"),
    ("The two-wheeler lives in the shed during winter.", "bike",
     "a red trek"),
    ("She pedals her bicycle to the market every Sunday.", "bike",
     "a red trek"),
    ("Siblings get a discount at the family reunion.", "sister", "Maria"),
    ("My sibling from Cordoba visits every summer.", "brother", "Lucas"),
    ("The medical appointment is covered by the clinic plan.", "doctor",
     "Dr. House"),
    ("The physician prescribed rest and plenty of water.", "doctor",
     "Dr. House"),
    ("The workplace occupies the entire fifth floor of Acme Tower.",
     "office", "acme tower"),
    ("Headquarters moved last year; the workspace changed accordingly.",
     "office", "acme tower"),
    ("Pie with mozzarella and tomato is the house specialty.", "pizza",
     "pepperoni"),
    ("The pizzeria's margherita uses only fresh basil.", "pizza",
     "pepperoni"),
    ("Blooms for the wedding were ordered weeks in advance.", "florist",
     "Dona Petals"),
    ("The flower shop on the corner closes at noon.", "florist",
     "Dona Petals"),
    ("The person next door waters our plants when we travel.", "neighbor",
     "Dona Rosa"),
    ("Our immediate neighbours borrowed the ladder yesterday.", "neighbor",
     "Dona Rosa"),
    ("Teeth cleaning is covered once a year by the plan.", "dentist",
     "Dra. Lopez"),
    ("The salon offers haircuts with a loyalty card.", "haircut",
     "18 dollars"),
    ("Passengers board the ferry from the northern dock.", "ferry",
     "12 dollars"),
    ("Overnight stays downtown average ninety a night.", "hotel",
     "140 dollars"),
    ("Rideshare receipts should be filed monthly.", "uber", "21 dollars"),
    ("The treadmill area requires clean sports shoes.", "gym",
     "Fitness One"),
    ("Flu shots are available at the pharmacy counter.", "meds",
     "amoxicillin 500mg"),
    ("Breakfast is served in the atrium until eleven.", "breakfast",
     "8 dollars"),
    ("The commuter rail stops two blocks away.", "train", "4.50 dollars"),
    ("Fuel for the mower is in the red canister.", "gas", "40 dollars"),
    ("Admission for the concert sells out fast.", "ticket", "55 dollars"),
    ("Coffee from the cart tastes better after ten.", "coffee",
     "3 dollars"),
]

# (doc sentence, record) - different subjects, no bridge
NEGATIVE = [
    ("The kitchen faucet was replaced in March.", "wifi", "net5"),
    ("The band plays at the stadium on Fridays.", "sister", "Maria"),
    ("The archive room requires badge access.", "plumber", "Sr. Garcia"),
    ("Onboarding documents live in the shared drive.", "vet", "Dr. Paws"),
    ("The atrium fountain runs on recycled water.", "bank", "Santander"),
    ("Locals celebrate the harvest festival in autumn.", "bike",
     "a red trek"),
    ("The elevator inspection happens each January.", "pizza",
     "pepperoni"),
    ("The loading dock accepts deliveries before six.", "gym",
     "Fitness One"),
    ("Thunderstorms are expected late tonight.", "car", "a blue 2014 golf"),
    ("The stained glass windows date from 1920.", "doctor", "Dr. House"),
    ("Volunteers sort donations on Saturdays.", "hotel", "140 dollars"),
    ("The roof deck opens after Memorial Day.", "florist", "Dona Petals"),
    ("Accounting closes the books on the fifth business day.", "neighbor",
     "Dona Rosa"),
    ("The choir rehearses Wednesdays at seven.", "train", "4.50 dollars"),
    ("Sunsets over the bay draw photographers.", "breakfast", "8 dollars"),
    ("The archive maintains microfilm of old newspapers.", "office",
     "acme tower"),
]

# (doc sentence, record) - shared content word, DIFFERENT subject
TRAP = [
    ("The office park has a fountain and benches.", "parking",
     "25 dollars"),
    ("The band's new album is called Garage Days.", "car",
     "a blue 2014 golf"),
    ("Coffee training happens in the annex each spring.", "coffee",
     "3 dollars"),
    ("The breakfast club meets to discuss novels.", "breakfast",
     "8 dollars"),
    ("The gym socks drawer is in the locker room.", "gym", "Fitness One"),
    ("The bank of screens in the control room glows blue.", "bank",
     "Santander"),
    ("A wedding planner coordinates the florist timeline.", "florist",
     "Dona Petals"),
    ("The bike messenger plot unfolds in chapter two.", "bike",
     "a red trek"),
    ("Ticket revenue funds the museum wing.", "ticket", "55 dollars"),
    ("Train tracks appear in the architectural model.", "train",
     "4.50 dollars"),
    ("Gas lamps line the historical district.", "gas", "40 dollars"),
    ("Ferry tales delight the children at story hour.", "ferry",
     "12 dollars"),
    ("The hotel of dictionaries sits in the library corner.", "hotel",
     "140 dollars"),
    ("Dental insurance documents the coverage limits.", "dentist",
     "Dra. Lopez"),
    ("Wifi history is covered in the networking course.", "wifi", "net5"),
    ("Pizza art adorns the cafeteria mural.", "pizza", "pepperoni"),
    ("The carpool notice board hangs by reception.", "car",
     "a blue 2014 golf"),
    ("Sister cities exchange students each autumn.", "sister", "Maria"),
    ("Vet tech programs enroll in the fall semester.", "vet", "Dr. Paws"),
    ("Office hours for the math faculty end at five.", "office",
     "acme tower"),
]


def generate():
    rng = random.Random(7)
    items = []
    for doc, title, value in POSITIVE:
        items.append({"kind": "pos", "doc": doc,
                     "record": {"title": title, "value": value},
                     "label": "related"})
    for doc, title, value in NEGATIVE:
        items.append({"kind": "neg", "doc": doc,
                      "record": {"title": title, "value": value},
                      "label": "unrelated"})
    for doc, title, value in TRAP:
        items.append({"kind": "trap", "doc": doc,
                      "record": {"title": title, "value": value},
                      "label": "unrelated"})
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["id"] = "J%03d" % (i + 1)
    return items


def words(text):
    # JOIN_STOP belongs to the tool implementation, which lives in
    # rebar-mcp; the engine proxy reads it over MCP like every other
    # tool-owned constant.
    stop = tool_ctl.JOIN_STOP
    return set(w for w in
                (__import__("re").findall(r"[a-z0-9]{4,}", text.lower()))
                if w not in stop)


def lexical_score(item):
    """The stage-1 join rule: any shared content stem (doc vs record
    title+value) means related."""
    dw = words(item["doc"])
    rw = words(item["record"]["title"] + " " + item["record"]["value"])
    return bool(dw & rw)


def score(items):
    rows = []
    tp = fp = tn = fn = 0
    for it in items:
        got = "related" if lexical_score(it) else "unrelated"
        ok = got == it["label"]
        lab, pred = it["label"], got
        if lab == "related" and pred == "related":
            tp += 1
        elif lab == "unrelated" and pred == "related":
            fp += 1
        elif lab == "unrelated" and pred == "unrelated":
            tn += 1
        else:
            fn += 1
        rows.append({"id": it["id"], "kind": it["kind"], "label": lab,
                     "pred": pred, "ok": ok, "doc": it["doc"],
                     "record": it["record"]})
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    by_kind = {}
    for k in ("pos", "neg", "trap"):
        sub = [r for r in rows if r["kind"] == k]
        by_kind[k] = {"n": len(sub), "ok": sum(r["ok"] for r in sub)}
    return {"precision": prec, "recall": rec, "tp": tp, "fp": fp,
            "tn": tn, "fn": fn, "by_kind": by_kind, "rows": rows}


def model_score(items, ckpt_path, device):
    """B3 scorer: the trained pair model answers related/unrelated per
    item. Prompt format matches train_pair.py exactly."""
    import torch  # lazy: the lexical mode needs no torch
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    from v6 import Rebar6
    from constants import EOT
    dev = torch.device(device)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=True)
    m = Rebar6(d=128, layers=8, **ck["arm_kw"]).to(dev)
    m.load_state_dict(ck["model"], strict=False)
    if "gates" in ck and hasattr(m, "gates"):
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.eval()
    rows = []
    tp = fp = tn = fn = 0
    for it in items:
        r = {"title": it["record"]["title"],
             "value": it["record"]["value"], "doc": it["doc"]}
        prompt = ("doc: %s\nrec: %s = %s\nrelated: "
                  % (r["doc"], r["title"], r["value"]))
        ids = [EOT] + list(bytes(prompt, "utf-8"))
        out = []
        with torch.no_grad():
            for _ in range(4):
                t = torch.tensor([ids + out], device=dev,
                                 dtype=torch.long)
                logits, _ = m(t, ids_cpu=t.cpu())
                nxt = int(logits[0, -1].argmax())
                if nxt >= 256 or nxt == 10:
                    break
                out.append(nxt)
        got = bytes(out).decode("utf-8", "replace").strip()
        pred = "related" if got == "yes" else "unrelated"
        ok = pred == it["label"]
        lab = it["label"]
        if lab == "related" and pred == "related":
            tp += 1
        elif lab == "unrelated" and pred == "related":
            fp += 1
        elif lab == "unrelated" and pred == "unrelated":
            tn += 1
        else:
            fn += 1
        rows.append({"id": it["id"], "kind": it["kind"], "label": lab,
                     "pred": pred, "ok": ok, "model_out": got,
                     "doc": it["doc"], "record": it["record"]})
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    by_kind = {}
    for k in ("pos", "neg", "trap"):
        sub = [r for r in rows if r["kind"] == k]
        by_kind[k] = {"n": len(sub), "ok": sum(r["ok"] for r in sub)}
    return {"scorer": "model:%s" % ckpt_path, "precision": prec,
            "recall": rec, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "by_kind": by_kind, "rows": rows}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None,
                    help="score with the trained pair model (B3)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if os.environ.get("REGEN"):
        items = generate()
        json.dump({"items": items}, open(BATTERY, "w"), indent=1)
        print("battery frozen: %d items -> %s" % (len(items), BATTERY))
    items = json.load(open(BATTERY))["items"]
    if a.ckpt:
        res = model_score(items, a.ckpt, a.device)
    else:
        res = score(items)
    json.dump(res, open(RESULTS, "w"), indent=1)
    print("PAIR battery: precision %.3f  recall %.3f  (tp %d fp %d tn %d fn %d)"
          % (res["precision"], res["recall"], res["tp"], res["fp"],
             res["tn"], res["fn"]))
    for k, v in res["by_kind"].items():
        print("  %-4s %d/%d ok" % (k, v["ok"], v["n"]))
    bad = [r for r in res["rows"] if not r["ok"] and r["kind"] == "trap"]
    if bad:
        print("trap joins (must be zero for B3):")
        for r in bad[:10]:
            print("  %s %s | %s" % (r["id"], r["doc"][:44],
                                    r["record"]["title"]))


if __name__ == "__main__":
    main()
