# Proven in proofs/RebarWriter.lean
"""Expressions with a derivative and a primitive, and the Lean text for both.

The catalogue reads words into a tree here rather than into a family per shape.
That is the whole point of this module: a product of a power and a sine is not a
new family, it is a product, and the rule for a product is one rule.

Two things make the result checkable rather than plausible. The first is that the
derivative is computed by the same rules Mathlib's lemmas state, so the value in
the statement is arithmetic over the tree and nothing is guessed. The second is
that the proof is `by simp`: Mathlib already knows every rule used here, so the
statement the tree renders is one Lean closes by itself, and a wrong rule would be
a failed compile rather than a wrong answer.

What is deliberately absent is as important. A logarithm, a square root and a
quotient all need a side condition - the argument is not zero, or the pieces are
differentiable - and `simp` cannot discharge those, so those shapes are refused
here rather than carried with a proof that does not close. The refusal names the
shape, so the reply says what was not read instead of going quiet.
"""

import re
from fractions import Fraction

#: The functions the rules below cover. A word outside this set is not an
#: expression this module can differentiate, and saying so is the honest answer.
FUNCTIONS = {"sin", "cos", "exp", "sqrt"}

#: What people write, in the token the parser reads.
SPELLINGS = {
    "sine": "sin", "sin": "sin",
    "cosine": "cos", "cos": "cos",
    "exponential": "exp", "exp": "exp",
    "squareroot": "sqrt", "sqrt": "sqrt",
}

#: The Lean name for each function.
LEAN = {"sin": "Real.sin", "cos": "Real.cos", "exp": "Real.exp", "sqrt": "Real.sqrt"}


class Refused(Exception):
    """A shape this module will not claim, with the reason in the message."""

    def __init__(self, reason):
        Exception.__init__(self, reason)
        self.reason = reason


def lex(text, var="x"):
    """Tokens of an expression, keeping function words instead of dropping them.

    The shared tokenizer in the catalogue treats an unknown word as a refusal,
    which is right for a claim and wrong here: `sin` is not an unknown word, it is
    a function, and the difference is the vocabulary below. The variable is the
    one word that is neither, so it is kept as itself.
    """
    out = []
    for part in (text or "").split():
        if part in ("+", "-", "*", "/", "^", "(", ")") or re.fullmatch(r"-?\d+", part):
            out.append(part)
            continue
        lowered = part.lower()
        if lowered == var:
            out.append(var)
        elif lowered in SPELLINGS:
            out.append(SPELLINGS[lowered])
        elif re.fullmatch(r"[A-Za-z]+", part):
            raise Refused(lowered)
        else:
            raise Refused(part)
    return out


class Parser(object):
    def __init__(self, tokens, var):
        self.tokens = tokens
        self.index = 0
        self.var = var

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self, token=None):
        got = self.peek()
        if got is None or (token is not None and got != token):
            raise Refused("an expression that ends early")
        self.index += 1
        return got

    def parse(self):
        tree = self.sum()
        if self.index != len(self.tokens):
            raise Refused(self.peek())
        return tree

    def sum(self):
        tree = self.product()
        while self.peek() in ("+", "-"):
            operator = self.take()
            right = self.product()
            tree = (operator, tree, right)
        return tree

    def product(self):
        tree = self.power()
        while self.peek() in ("*", "/"):
            operator = self.take()
            right = self.power()
            tree = (operator, tree, right)
        return tree

    def power(self):
        tree = self.unary()
        if self.peek() == "^":
            self.take()
            exponent = self.peek()
            if exponent is None or not re.fullmatch(r"\d+", exponent):
                raise Refused("a power that is not a whole number")
            self.take()
            tree = ("^", tree, int(exponent))
        return tree

    def unary(self):
        if self.peek() == "-":
            self.take()
            return ("neg", self.unary())
        return self.atom()

    def atom(self):
        token = self.peek()
        if token is None:
            raise Refused("an expression that ends early")
        if token == "(":
            self.take()
            tree = self.sum()
            self.take(")")
            return tree
        if re.fullmatch(r"-?\d+", token):
            self.take()
            return ("num", Fraction(int(token)))
        if token in FUNCTIONS:
            self.take()
            argument = self.unary()
            if token == "sqrt":
                # The rule for sqrt carries a side condition, so this module
                # refuses it rather than carrying a proof that cannot close.
                raise Refused("a square root")
            return (token, argument)
        if token == self.var:
            self.take()
            return ("var",)
        raise Refused(token)


def parse(text, var="x"):
    """The tree these words name, or a Refused saying which word stopped it."""
    return Parser(lex(text, var), var).parse()


def is_number(tree):
    return tree[0] == "num"


def number(tree):
    return tree[1] if tree[0] == "num" else None


def zero(tree):
    return is_number(tree) and tree[1] == 0


def one(tree):
    return is_number(tree) and tree[1] == 1


def simplify(tree):
    """Fold the constants the rules leave behind.

    Without this a derivative reads `1 * x ^ 1 + 0` where it should read `x`, and
    the value in the statement would be arithmetically right and unreadable.
    """
    if tree[0] in ("num", "var"):
        return tree
    if tree[0] == "neg":
        inner = simplify(tree[1])
        if zero(inner):
            return ("num", Fraction(0))
        if number(inner) is not None:
            return ("num", -number(inner))
        return ("neg", inner)
    if tree[0] in FUNCTIONS:
        return (tree[0], simplify(tree[1]))
    if tree[0] == "^":
        # The exponent is a number, not a tree, so it is not simplified into.
        base, exponent = simplify(tree[1]), tree[2]
        if exponent == 0:
            return ("num", Fraction(1))
        if exponent == 1:
            return base
        if number(base) is not None:
            return ("num", number(base) ** exponent)
        return ("^", base, exponent)
    operator, left, right = tree[0], simplify(tree[1]), simplify(tree[2])
    if operator == "+":
        if zero(left):
            return right
        if zero(right):
            return left
        if number(left) is not None and number(right) is not None:
            return ("num", number(left) + number(right))
        return ("+", left, right)
    if operator == "-":
        if right[0] == "neg":
            # "a - (-b)" reads as "a + b", which is what a primitive at a lower
            # bound looks like whenever the primitive carries its own minus.
            return simplify(("+", left, right[1]))
        if zero(right):
            return left
        if zero(left):
            return ("neg", right)
        if number(left) is not None and number(right) is not None:
            return ("num", number(left) - number(right))
        return ("-", left, right)
    if operator == "*":
        if number(left) == -1:
            return ("neg", right)
        if number(right) == -1:
            return ("neg", left)
        if is_number(left) and right[0] == "*" and is_number(right[1]):
            # A primitive multiplies its own coefficient onto the term's, and
            # "3 * (1 / 3) * t ^ 3" is the same term as "t ^ 3".
            return simplify(("*", ("num", number(left) * number(right[1])), right[2]))
        if zero(left) or zero(right):
            return ("num", Fraction(0))
        if one(left):
            return right
        if one(right):
            return left
        if number(left) is not None and number(right) is not None:
            return ("num", number(left) * number(right))
        return ("*", left, right)
    if operator == "/":
        if zero(left):
            return ("num", Fraction(0))
        if one(right):
            return left
        if number(left) is not None and number(right) is not None and number(right) != 0:
            return ("num", number(left) / number(right))
        return ("/", left, right)
    raise Refused("an operator with no rule")


def differentiate(tree):
    """The derivative of the tree, by the rules Mathlib states.

    Every rule here is one of Mathlib's: sums add, products follow the product
    rule, a power brings its exponent down, and the three functions carry their
    own derivative. A shape without a rule is a Refused, not a guess.
    """
    tree = simplify(tree)
    kind = tree[0]
    if kind == "num":
        return ("num", Fraction(0))
    if kind == "var":
        return ("num", Fraction(1))
    if kind == "neg":
        return simplify(("neg", differentiate(tree[1])))
    if kind == "+":
        return simplify(("+", differentiate(tree[1]), differentiate(tree[2])))
    if kind == "-":
        return simplify(("-", differentiate(tree[1]), differentiate(tree[2])))
    if kind == "*":
        left, right = tree[1], tree[2]
        return simplify(("+", simplify(("*", differentiate(left), right)),
                         simplify(("*", left, differentiate(right)))))
    if kind == "^":
        inner, exponent = tree[1], tree[2]
        if exponent == 0:
            return ("num", Fraction(0))
        raised = simplify(("^", inner, exponent - 1)) if exponent - 1 != 1 else inner
        return simplify(("*", simplify(("num", Fraction(exponent))),
                         simplify(("*", raised, differentiate(inner)))))
    if kind == "sin":
        return simplify(("*", ("cos", tree[1]), differentiate(tree[1])))
    if kind == "cos":
        return simplify(("neg", simplify(("*", ("sin", tree[1]), differentiate(tree[1])))))
    if kind == "exp":
        return simplify(("*", tree, differentiate(tree[1])))
    if kind == "/":
        # The quotient rule needs the divisor nonzero, and `simp` cannot belong
        # to a side condition it was not given, so this is a refusal by shape.
        raise Refused("a quotient")
    raise Refused(kind)


#: Rendering precedence: a sum inside a product needs brackets, a product inside
#: a product does not.
SUM, PRODUCT, POWER, ATOM = 0, 1, 2, 3


def lean(tree, var="x", level=SUM):
    """The Lean text for the tree, parenthesised by precedence."""
    kind = tree[0]
    if kind == "num":
        value = tree[1]
        if value.denominator == 1:
            return str(value.numerator) if value >= 0 else "(%d)" % value.numerator
        return "(%d / %d)" % (value.numerator, value.denominator)
    if kind == "var":
        return var
    if kind in FUNCTIONS:
        return "%s (%s)" % (LEAN[kind], lean(tree[1], var, SUM))
    if kind == "neg":
        return "-%s" % lean(tree[1], var, POWER)
    if kind == "^":
        text = "%s ^ %d" % (lean(tree[1], var, ATOM), tree[2])
        return "(%s)" % text if level > POWER else text
    if kind in ("+", "-"):
        text = "%s %s %s" % (lean(tree[1], var, SUM), kind, lean(tree[2], var, SUM))
        return "(%s)" % text if level > SUM else text
    if kind == "*":
        text = "%s * %s" % (lean(tree[1], var, PRODUCT), lean(tree[2], var, PRODUCT))
        return "(%s)" % text if level > PRODUCT else text
    if kind == "/":
        text = "%s / %s" % (lean(tree[1], var, PRODUCT), lean(tree[2], var, POWER))
        return "(%s)" % text if level > PRODUCT else text
    raise Refused(kind)


def latex(tree, level=SUM):
    """The same tree for a person: powers up, products with a dot.

    The precedence is the one `lean` uses, because the display is a rendering of
    the same tree rather than a second expression: a sum inside a product needs
    its brackets, or the formula shown is not the formula proved.
    """
    kind = tree[0]
    if kind == "num":
        value = tree[1]
        text = (str(value.numerator) if value.denominator == 1
                else "\\frac{%d}{%d}" % (value.numerator, value.denominator))
        return "(%s)" % text if value < 0 and level > SUM else text
    if kind == "var":
        return "x"
    if kind in ("sin", "cos"):
        return "\\%s %s" % (kind, latex(tree[1]))
    if kind == "exp":
        return "e^{%s}" % latex(tree[1])
    if kind == "sqrt":
        return "\\sqrt{%s}" % latex(tree[1])
    if kind == "neg":
        return "-%s" % latex(tree[1], POWER)
    if kind == "^":
        text = "%s^{%d}" % (latex(tree[1], ATOM), tree[2])
        return "(%s)" % text if level > POWER else text
    if kind == "*":
        left, right = tree[1], tree[2]
        if left[0] == "num" and left[1] == 1:
            return latex(right, level)
        if left[0] == "num" and left[1] == -1:
            text = "-%s" % latex(right, PRODUCT)
        elif left[0] == "num" and left[1] < 0:
            text = "-%s" % latex(("*", ("num", -left[1]), right), PRODUCT)
        else:
            text = "%s \\cdot %s" % (latex(left, PRODUCT),
                                     latex(right, PRODUCT))
        return "(%s)" % text if level > PRODUCT else text
    if kind == "/":
        text = "\\frac{%s}{%s}" % (latex(tree[1]), latex(tree[2]))
        return "(%s)" % text if level > PRODUCT else text
    if kind in ("+", "-"):
        left, right = latex(tree[1], SUM), latex(tree[2], SUM)
        # `a + -b` is `a - b`, and writing it that way is what keeps a compiled
        # formula readable once the brackets are in the right place.
        if kind == "+" and right.startswith("-"):
            text = "%s - %s" % (left, right[1:])
        else:
            text = "%s %s %s" % (left, kind, right)
        return "(%s)" % text if level > SUM else text
    raise Refused(kind)


def primitive(tree):
    """An antiderivative of the tree, or a Refused when the table has no entry.

    The table is small on purpose. A power, a sine, a cosine and an exponential
    have primitives that Mathlib states and `simp` rewrites, so every entry here
    is backed by a lemma; the integral of a product is not in the table because
    by parts needs the two factors named, which is a proof, not a rule.
    """
    tree = simplify(tree)
    kind = tree[0]
    if kind == "num":
        return simplify(("*", tree, ("var",)))
    if kind == "var":
        return simplify(("*", ("num", Fraction(1, 2)), ("^", ("var",), 2)))
    if kind == "neg":
        return simplify(("neg", primitive(tree[1])))
    if kind == "+":
        return simplify(("+", primitive(tree[1]), primitive(tree[2])))
    if kind == "-":
        return simplify(("-", primitive(tree[1]), primitive(tree[2])))
    if kind == "^":
        if tree[1] != ("var",):
            raise Refused("a power whose base is not the variable")
        return simplify(("*", ("num", Fraction(1, tree[2] + 1)),
                         ("^", ("var",), tree[2] + 1)))
    if kind in FUNCTIONS:
        if tree[1] != ("var",):
            # The chain rule would need the inner derivative, and a primitive of
            # `sin (2x)` is not a table entry: it is a substitution.
            raise Refused("a %s of something other than the variable" % kind)
        if kind == "sin":
            return ("neg", ("cos", ("var",)))
        if kind == "cos":
            return ("sin", ("var",))
        if kind == "exp":
            return ("exp", ("var",))
        raise Refused("sqrt")
    if kind == "*":
        left, right = tree[1], tree[2]
        if is_number(left):
            return simplify(("*", left, primitive(right)))
        if is_number(right):
            return simplify(("*", right, primitive(left)))
        raise Refused("a product of two things that both depend on the variable")
    raise Refused(kind)


def substitute(tree, point):
    """The tree with its variable replaced by a number."""
    kind = tree[0]
    if kind == "var":
        return ("num", Fraction(point))
    if kind == "num":
        return tree
    if kind == "neg":
        return ("neg", substitute(tree[1], point))
    if kind in FUNCTIONS:
        return (kind, substitute(tree[1], point))
    if kind == "^":
        return ("^", substitute(tree[1], point), tree[2])
    return (kind, substitute(tree[1], point), substitute(tree[2], point))


def mentions(tree, names):
    """Whether the tree contains any of these functions."""
    kind = tree[0]
    if kind in names:
        return True
    if kind in ("num", "var"):
        return False
    if kind in FUNCTIONS:
        return mentions(tree[1], names)
    if kind == "^":
        return mentions(tree[1], names)
    return mentions(tree[1], names) or mentions(tree[2], names)
