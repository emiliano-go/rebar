"""Extend registry nouns for common real-world vocab (A3 finding fix):
- meds: the 10 common OTC/prescription meds (unregistered meds refused even
  behind the novel gate because 'dose' was not a novel anchor)
- books: the 11 classics used across data/batteries
- shopping: common groceries (mark/remove resolution needs registry nouns)
- expenses: common expense items
Idempotent: skips words already present. indent=1 matches _save_registry.
"""
import json

REG = "/home/eclipse/Documents/GitHub/rebar/tool_system/tools_registry.json"
ADD = {
    "meds": ["ibuprofen", "metformin", "loratadine", "sertraline", "aspirin",
             "melatonin", "omeprazole", "voltaren", "paracetamol",
             "antihistamine"],
    "books": ["martian", "siren", "neuromancer", "foundation", "hyperion",
              "ulysses", "beowulf", "hamlet", "emma", "persuasion",
              "middlemarch"],
    "shopping": ["bananas", "rice", "pasta", "cookies", "tea", "sugar",
                 "salt", "oil", "vinegar", "napkins", "shampoo",
                 "toothpaste", "ketchup", "honey", "oats", "yogurt",
                 "cereal", "tuna"],
    "expenses": ["uber", "train", "gas", "hotel", "breakfast", "ferry",
                 "ticket"],
}
reg = json.load(open(REG))
for t in reg["tools"]:
    add = ADD.get(t["name"])
    if not add:
        continue
    spec = t.setdefault("nouns", {}).setdefault("specific", [])
    for w in add:
        if w not in spec:
            spec.append(w)
    print("%s: %d specific nouns" % (t["name"], len(spec)))
with open(REG, "w") as fh:
    json.dump(reg, fh, indent=1)
print("registry updated")
