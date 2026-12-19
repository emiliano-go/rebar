"""Synthetic code tasks for the codeverify gates and the bench.

These are written for this repository: no benchmark question, answer or
hidden test is copied from anywhere. Each task is a small program with a
description, a correct implementation, a buggy variant and hidden-style
tests written from the description - not from the implementation - so an
implementation that merely agrees with itself does not pass them.

The buggy variant is the "before" of a fix: a patch verifier should accept
buggy -> correct under the hidden tests and reject correct -> buggy. The
generated characterization tests are scored separately, because they are
derived from behaviour and can only tell the two apart when the synthesized
calls happen to reach the difference.
"""

TASKS = [
    {
        "id": "slugify",
        "spec": "Lowercase a title, turn runs of spaces into single dashes "
                "and drop punctuation.",
        "module": "slugify.py",
        "correct": '''\
import re


def slugify(title):
    """Turn a title into a URL slug.

    >>> slugify("Hello World")
    'hello-world'
    """
    text = re.sub(r"[^a-z0-9\\s-]", "", (title or "").lower())
    return re.sub(r"[\\s-]+", "-", text).strip("-")
''',
        "buggy": '''\
import re


def slugify(title):
    return re.sub(r"\\s+", "-", title or "")
''',
        "hidden": '''\
import slugify


def test_lowercases():
    assert slugify.slugify("Hello World") == "hello-world"


def test_collapses_and_drops_punctuation():
    assert slugify.slugify("  A,  B!  ") == "a-b"


def test_empty():
    assert slugify.slugify("") == ""
''',
    },
    {
        "id": "median",
        "spec": "Return the median of a list of numbers; the middle value "
                "when sorted, the mean of the two middle ones for an even "
                "length; raise ValueError on an empty list.",
        "module": "statsy.py",
        "correct": '''\
def median(values):
    """The middle of the sorted values, or the mean of the middle two."""
    nums = sorted(values)
    if not nums:
        raise ValueError("median of an empty list")
    mid = len(nums) // 2
    if len(nums) % 2:
        return nums[mid]
    return (nums[mid - 1] + nums[mid]) / 2
''',
        "buggy": '''\
def median(values):
    if not values:
        raise ValueError("median of an empty list")
    return values[len(values) // 2]
''',
        "hidden": '''\
import pytest
import statsy


def test_odd():
    assert statsy.median([3, 1, 2]) == 2


def test_even():
    assert statsy.median([4, 1, 3, 2]) == 2.5


def test_empty_refuses():
    with pytest.raises(ValueError):
        statsy.median([])
''',
    },
    {
        "id": "parse_kv",
        "spec": "Parse 'key=value' lines, ignoring blanks and '#' comments; "
                "a line without '=' is a ValueError naming the line number; "
                "duplicate keys keep the last value.",
        "module": "kv.py",
        "correct": '''\
def parse_kv(text):
    out = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError("line %d has no '='" % number)
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out
''',
        "buggy": '''\
def parse_kv(text):
    out = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out
''',
        "hidden": '''\
import pytest
import kv


def test_basic_and_comments():
    assert kv.parse_kv("a=1\\n# note\\n\\nb = 2\\n") == {"a": "1", "b": "2"}


def test_bad_line_names_number():
    with pytest.raises(ValueError) as exc:
        kv.parse_kv("a=1\\nbroken\\n")
    assert "2" in str(exc.value)


def test_last_wins():
    assert kv.parse_kv("a=1\\na=2\\n") == {"a": "2"}
''',
    },
    {
        "id": "bank",
        "spec": "A bank account starts empty; deposit adds, withdraw removes "
                "only when the balance covers it (otherwise ValueError and "
                "no change), and balance reports the amount.",
        "module": "bank.py",
        "correct": '''\
class BankAccount:
    def __init__(self):
        self.balance = 0

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("deposit must be positive")
        self.balance += amount
        return self.balance

    def withdraw(self, amount):
        if amount <= 0 or amount > self.balance:
            raise ValueError("withdraw must be positive and covered")
        self.balance -= amount
        return self.balance
''',
        "buggy": '''\
class BankAccount:
    def __init__(self):
        self.balance = 0

    def deposit(self, amount):
        self.balance += amount
        return self.balance

    def withdraw(self, amount):
        self.balance -= amount
        return self.balance
''',
        "hidden": '''\
import pytest
import bank


def test_deposit_and_balance():
    acc = bank.BankAccount()
    assert acc.deposit(10) == 10
    assert acc.balance == 10


def test_withdraw_covered():
    acc = bank.BankAccount()
    acc.deposit(10)
    assert acc.withdraw(4) == 6


def test_overdraft_refused_and_unchanged():
    acc = bank.BankAccount()
    acc.deposit(5)
    with pytest.raises(ValueError):
        acc.withdraw(6)
    assert acc.balance == 5
''',
    },
    {
        "id": "clamp",
        "spec": "Clamp x into [lo, hi]; when lo > hi the bounds are swapped "
                "rather than inverted.",
        "module": "clamp.py",
        "correct": '''\
def clamp(x, lo, hi):
    if lo > hi:
        lo, hi = hi, lo
    return max(lo, min(x, hi))
''',
        "buggy": '''\
def clamp(x, lo, hi):
    return max(lo, min(x, hi))
''',
        "hidden": '''\
import clamp


def test_inside():
    assert clamp.clamp(5, 0, 10) == 5


def test_below_and_above():
    assert clamp.clamp(-1, 0, 10) == 0
    assert clamp.clamp(11, 0, 10) == 10


def test_swapped_bounds():
    assert clamp.clamp(5, 10, 0) == 5
''',
    },
    {
        "id": "read_config",
        "spec": "Read 'key=value' lines from a path, strip whitespace, skip "
                "comments and blanks, and raise FileNotFoundError when the "
                "file is missing.",
        "module": "config_reader.py",
        "correct": '''\
def read_config(path):
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip()
    return out
''',
        "buggy": '''\
def read_config(path):
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    out = {}
    for line in text.splitlines():
        key, _, value = line.partition("=")
        out[key] = value
    return out
''',
        "hidden": '''\
import pytest
import config_reader


def test_reads_and_skips(tmp_path):
    path = tmp_path / "app.conf"
    path.write_text("a=1\\n# note\\n\\nb = 2\\n")
    assert config_reader.read_config(str(path)) == {"a": "1", "b": "2"}


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        config_reader.read_config(str(tmp_path / "nope.conf"))
''',
    },
]

# Cases for behaviours the task list does not cover: nondeterminism, I/O
# that must be mocked, an unbounded loop, and a missing dependency.
EXTRA = {
    "flaky": '''\
import random


def roll(sides):
    return random.randint(1, sides)
''',
    "external": '''\
import time


def slow_double(value):
    time.sleep(0.05)
    return value * 2
''',
    "timeout": '''\
def spin(limit):
    total = 0
    while True:
        total += 1
''',
    "missing_dep": '''\
import definitely_missing_module_xyz as dep


def shape(value):
    return dep.make(value)
''',
}
