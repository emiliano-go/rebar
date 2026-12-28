"""Word problems with the one arithmetic expression that answers each, from open data.

GSM8K (MIT) marks every calculation as <<a*b=c>>; earlier results are put back into later
steps, so the final expression uses only numbers from the problem and everyday constants.
ASDiv (CC BY-NC 4.0) and MAWPS give one equation per problem. SVAMP is kept out: it is the test.

    python -m training.reason.expr_data /data/agent-work/reason-data
"""
import ast
import csv
import json
import re
import sys
from pathlib import Path

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")
STEP = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
CONSTANTS = ("1", "2", "3", "4", "5", "6", "7", "10", "12", "24", "30", "52", "60", "100", "1000", "0.5")
OK = (ast.Expression, ast.BinOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UnaryOp, ast.USub)


def plain(text: str) -> str:
    """The number as the grammar offers it: no thousands separator, no trailing .0."""
    text = text.replace(",", "")
    if "." in text:
        text = text.rstrip("0").rstrip(".") or "0"
    return "0" + text if text.startswith(".") else text


def numbers(problem: str) -> list[str]:
    return list(dict.fromkeys(plain(n) for n in NUM.findall(problem)))


def value(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")
    if not all(isinstance(n, OK) for n in ast.walk(tree)):
        raise ValueError(expr)
    return float(eval(compile(tree, "expr", "eval"), {"__builtins__": {}}))


def spaced(expr: str, allowed: set[str]) -> str | None:
    """The expression in the grammar's own writing, or None if it uses a number we do not offer."""
    tokens = re.findall(r"\d+(?:\.\d+)?|\.\d+|[()+\-*/]|\S", expr.replace(",", ""))
    out = [plain(t) if t[0].isdigit() or t[0] == "." else t for t in tokens]
    if any(t not in "()+-*/" and t not in allowed for t in out):
        return None
    return " ".join(out).replace("( ", "(").replace(" )", ")")


def gsm(problem: str, answer: str) -> str | None:
    known = set(numbers(problem))
    results: dict[str, str] = {}
    last = None
    for expr, result in STEP.findall(answer):
        def put(match):
            n = plain(match.group(0))
            return f"({results[n]})" if n in results and n not in known else n
        last = NUM.sub(put, expr.replace("$", ""))
        results[plain(result.strip().lstrip("$"))] = last
    gold = answer.split("####")[-1].strip().replace(",", "")
    if last is None or len(last) > 120 or abs(value(last) - float(gold)) > 1e-6:
        return None
    return spaced(last, known | set(CONSTANTS))


def rows(root: Path):
    import pyarrow.parquet as pq

    for row in pq.read_table(root / "gsm8k/main/train-00000-of-00001.parquet").to_pylist():
        yield "gsm8k", row["question"], lambda r=row: gsm(r["question"], r["answer"])
    for path in sorted((root / "asdiv").rglob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            text = f"{row['body']} {row['question']}"
            eq = str(row["formula"]).split("=")[0]
            yield "asdiv", text, lambda e=eq, t=text: spaced(e, set(numbers(t)) | set(CONSTANTS))
    with (root / "mawps/MAWPS.csv").open() as f:
        for row in csv.DictReader(f):
            values = [plain(v) for v in row["Numbers"].split()]

            def put(t, values=values):
                return re.sub(r"N_(\d+)", lambda m: values[int(m.group(1))], t)

            text, eq = put(row["Question"]), put(row["Equation"])
            yield "mawps", text, lambda e=eq, t=text: spaced(e, set(numbers(t)) | set(CONSTANTS))


def main() -> None:
    import collections

    root = Path(sys.argv[1])
    kept, dropped, seen = [], collections.Counter(), set()
    # the test problems were written by altering training-set problems: drop the near copies
    test = [set(re.findall(r"[a-z]+", f"{r['Body']} {r['Question']}".lower()))
            for r in json.loads((root.parent / "svamp/test.json").read_text())]
    for source, text, expr in rows(root):
        try:
            got = expr()
        except (ValueError, SyntaxError, ZeroDivisionError, KeyError):
            got = None
        if got is None or text in seen or not any(c in got for c in "+-*/"):
            dropped[source] += 1
            continue
        words = set(re.findall(r"[a-z]+", text.lower()))
        if any(len(words & t) > 0.6 * len(words | t) for t in test):
            dropped["like-test"] += 1
            continue
        seen.add(text)
        kept.append({"source": source, "text": text, "expr": got})
    with (root / "expr_train.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in kept)
    print("kept", collections.Counter(r["source"] for r in kept), "dropped", dropped)
    print(json.dumps(kept[0]), json.dumps(kept[-1]), sep="\n")


if __name__ == "__main__":
    main()
