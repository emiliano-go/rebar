"""Identifier binding and value plausibility: unit gates.

Run from the repo root:
    python core_py/argument_binding_test.py

Pure functions, no engine and no registry. Exit 0 iff every gate passes.
"""
import sys

sys.path.insert(0, "core_py")

import argument_binding as B  # noqa: E402

GATES = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%-46s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)


# -- candidates ------------------------------------------------------------
text = ("I am Yusuf Rossi, order #W2378156 on 2024-05-15, reservation "
        "EHGLP3, user emma_kim_9957, 42 dollars, mail y@example.com")
vals = [v for v, _p, _k in B.identifier_candidates(text)]
gate("hash id is a candidate", "#W2378156" in vals)
gate("upper code is a candidate", "EHGLP3" in vals)
gate("handle is a candidate", "emma_kim_9957" in vals)
gate("email is a candidate", "y@example.com" in vals)
gate("date is not a candidate", "2024-05-15" not in vals)
gate("bare number is not a candidate", "42" not in vals)
gate("excluded word is dropped",
     not B.identifier_candidates("#secret", exclude={"#secret"}))

# -- binding ---------------------------------------------------------------
fields = {"order_id": "value@order_id", "product_id": "value@product_id"}
args = {}
filled = B.bind_identifiers(fields, args, "order #W2378156 please")
gate("id binds to the entity it stands beside", args.get("order_id") == "#W2378156",
     repr(args))
gate("another entity is not filled from it", "product_id" not in args)
gate("filled fields are reported", filled == ["order_id"])

args = {}
B.bind_identifiers({"order_id": "value@order_id"}, args,
                   "maybe #W1 or #W2, not sure")
gate("a tie is never guessed", args == {})

args = {"order_id": "#W1"}
B.bind_identifiers({"order_id": "value@order_id"}, args, "#W2")
gate("an existing value is never rewritten", args == {"order_id": "#W1"})

args = {}
B.bind_identifiers({"user_id": "value@user_id"}, args,
                   "my id is emma_kim_9957")
gate("handle binds to a user id", args.get("user_id") == "emma_kim_9957")

# -- shaping ---------------------------------------------------------------
gate("first name is one word", B.shape_value("first_name", "Yusuf Rossi") == "Yusuf")
gate("last name is the last word",
     B.shape_value("last_name", "Yusuf Rossi") == "Rossi")
gate("zip keeps its digits", B.shape_value("zip", "code 19122") == "19122")
gate("email is extracted from prose",
     B.shape_value("email", "mail y@example.com please") == "y@example.com")
gate("an unrelated value is untouched", B.shape_value("city", "New York") == "New York")

# -- plausibility ----------------------------------------------------------
gate("an anchor word is not a value",
     not B.plausible_value("order_id", {"type": "string"}, "id"))
gate("a clause is not an identifier",
     not B.plausible_value("item_ids", {"type": "string"}, "user said"))
gate("an email parameter needs an address",
     not B.plausible_value("email", {"type": "string"}, "ID"))
gate("an email address is plausible",
     B.plausible_value("email", {"type": "string"}, "y@example.com"))
gate("a numeric string is plausible for a number",
     B.plausible_value("amount", {"type": "number"}, "12.5"))
gate("a word is not plausible for a number",
     not B.plausible_value("amount", {"type": "number"}, "twelve"))
gate("an id with a digit is plausible",
     B.plausible_value("order_id", {"type": "string"}, "W2378156"))

bad = [n for n, ok in GATES if not ok]
print("\n%d/%d gates passed" % (len(GATES) - len(bad), len(GATES)))
sys.exit(1 if bad else 0)
