"""Synthetic task generators for the super-gap-model-learning prototypes.

Two families, both with an exact symbolic verifier and a latent state that a
deterministic organ would know for free:

* RPN stack arithmetic: ``3 4 + 2 * = 14`` over a stack machine. The stack
  depth after every byte is known, which is the "organ state" for the
  auxiliary-supervision experiments. Generalisation axes: maximum depth and
  operand range held out from training.
* Schema tool calls: a JSON call drawn from a schema family. Generalisation
  axis: held-out function names and argument keys.

No benchmark data is used or imitated; both generators are written here.
"""
import random

OPS = ["+", "-", "*"]


def rpn_program(rng, max_depth=4, max_len=9, max_val=9):
    """Return (text, depth_per_byte, result). Text ends with ' = <result>\\n'."""
    stack = []
    toks = []
    depth = 0
    for _ in range(rng.randint(2, max_len)):
        choice = rng.random()
        if not stack or (choice < 0.55 and len(stack) < max_depth):
            v = rng.randint(0, max_val)
            stack.append(v)
            toks.append(str(v))
        elif choice < 0.9 and len(stack) >= 2:
            b = stack.pop()
            a = stack.pop()
            op = rng.choice(OPS)
            if op == "+":
                r = a + b
            elif op == "-":
                r = a - b
            else:
                r = a * b
            stack.append(r)
            toks.append(op)
        elif stack:
            stack.append(stack[-1])
            toks.append("dup")
    while len(stack) > 1:
        b = stack.pop()
        a = stack.pop()
        stack.append(a + b)
        toks.append("+")
    res = stack[0]
    text = " ".join(toks) + " = " + str(res) + "\n"
    # latent depth after each byte: recompute by replaying tokens
    depths = []
    st = []
    for ti, tok in enumerate(toks):
        sep = 1 if ti < len(toks) - 1 else 0
        if tok.lstrip("-").isdigit():
            st.append(int(tok))
        elif tok in OPS:
            if len(st) >= 2:
                b = st.pop(); a = st.pop(); st.append(a + b)
        elif tok == "dup" and st:
            st.append(st[-1])
        depths.extend([len(st)] * (len(tok) + sep))
    depths.extend([1] * (len(" = %d\n" % res)))
    assert len(depths) == len(text.encode()), (len(depths), len(text), text)
    return text, depths, res


def rpn_batch(n, seed=0, max_depth=4, max_len=9, max_val=9):
    rng = random.Random(seed)
    out = [rpn_program(rng, max_depth, max_len, max_val) for _ in range(n)]
    return out


def pack_rpn(items, seq=192):
    """Byte tensor + aux depth tensor (depth+1, 0 = ignore) padded/truncated."""
    import torch
    xs, auxs = [], []
    for text, depths, _ in items:
        b = list(text.encode())
        a = [d + 1 for d in depths]
        xs.append(b[:seq + 1])
        auxs.append(a[:seq + 1])
    L = max(len(x) for x in xs)
    X = torch.zeros(len(xs), L, dtype=torch.long)
    A = torch.zeros(len(xs), L, dtype=torch.long)
    for i, (x, a) in enumerate(zip(xs, auxs)):
        X[i, :len(x)] = torch.tensor(x)
        A[i, :len(a)] = torch.tensor(a)
    return X, A


FUNCS = {
    "get_weather": {"city": "str", "unit": "enum:c|f"},
    "set_timer": {"seconds": "int", "label": "str"},
    "send_note": {"to": "str", "body": "str"},
    "lookup": {"query": "str", "limit": "int"},
    "convert": {"value": "int", "from": "enum:km|mi", "to": "enum:km|mi"},
}
CITIES = ["Oslo", "Lima", "Pune", "Cork", "Kyiv", "Baku"]
WORDS = ["alpha", "beta", "gamma", "delta", "omega"]


def tool_call(rng, funcs=None):
    funcs = funcs or list(FUNCS)
    name = rng.choice(funcs)
    schema = FUNCS[name]
    args = {}
    for k, t in schema.items():
        if t == "str":
            args[k] = rng.choice(CITIES + WORDS)
        elif t == "int":
            args[k] = rng.randint(1, 99)
        elif t.startswith("enum:"):
            args[k] = rng.choice(t.split(":", 1)[1].split("|"))
    return '{"name": "%s", "args": %s}' % (
        name, "{" + ", ".join('"%s": "%s"' % (k, v) if isinstance(v, str) else '"%s": %d' % (k, v)
                             for k, v in args.items()) + "}")


def rpn_from_tokens(toks):
    """Replay a valid token list -> (text, depth_per_byte, result), or raise."""
    st = []
    depths = []
    for tok in toks:
        if tok.lstrip("-").isdigit():
            st.append(int(tok))
        elif tok in OPS:
            b, a = st.pop(), st.pop()
            st.append(a + b if tok == "+" else a - b if tok == "-" else a * b)
        elif tok == "dup":
            st.append(st[-1])
        else:
            raise ValueError(tok)
        depths.extend([len(st)] * (len(tok) + 1))
    res = st[-1]
    text = " ".join(toks) + " = " + str(res) + "\n"
    depths = depths[:-1] + [len(st)] * len(" = %d\n" % res)
    assert len(depths) == len(text), (len(depths), len(text), text)
    return text, depths, res
