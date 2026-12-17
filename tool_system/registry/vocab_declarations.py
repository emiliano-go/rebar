"""Tool-owned routing-vocabulary declarations (Stage 2).

ONE source per built-in record tool: each entry here belongs to the tool it
names. `tool_system/build_vocab.py` merges these declarations plus the global
verb banks into the generated `tool_system/fixtures/vocab.json`. Do not edit
that artifact by hand — edit here and rebuild (see `test_vocab_drift.py`).

Duplicate declarations (same tool name twice, or a verb listed twice in one
bank) make the build fail. Consent phrases are NOT here: they belong to the
docs flow in `tools/docs_layer.py` (see report).
"""
from __future__ import annotations

# Global ordered verb banks. Order is routing-significant (earliest hit wins),
# so these lists must be preserved verbatim by the generator.
CREATE_VERBS = ["schedule","book","add","create","set up","log","record","remember","file","open","approve","remind","spend","spent","paid","put","toss","grab","blew","took","register","arrange","organise","organize","jot down","note down","make a note","cost me","note that"]
EDIT_VERBS = ["move","reschedule","edit","change","push","update","mark","flag","tick"]
DELETE_VERBS = ["cancel","delete","remove","drop","scratch","forget"]
QUERY_VERBS = ["what","which","show","list","when","how much","how many","who"]
QUESTION_WORDS = ["what","who","when","where","why","how","which","whose"]

# One declaration per built-in record tool (27). Keywords/strong/nouns are the
# tool's own routing vocabulary, currently mirrored from its registry spec;
# req_fields are the fields its create gate requires before it can act.
TOOLS = [    {'name': 'meetings', 'keywords': ['meeting', 'meetings', 'schedule', 'reschedule', 'appointment', 'calendar', 'standup', 'lunch', 'coffee', 'call', 'sync', 'review', 'dentist', 'gym', 'breakfast', '1:1', 'podiatrist', 'retro', 'offsite', 'session', 'budget'], 'strong': [], 'nouns': {'specific': ['standup', 'dentist', 'gym', 'lunch', 'coffee', 'review', 'sync', 'retro', 'call', '1:1', 'breakfast', 'podiatrist', 'offsite', 'follow-up', 'board'], 'generic': ['meeting', 'appointment', 'session', 'slot']}, 'req_fields': ['date', 'time']},
    {'name': 'expenses', 'keywords': ['spend', 'spent', 'expense', 'expenses', 'dollars', 'bucks', 'paid', 'purchase', 'bill', 'budget', 'log'], 'strong': ['spend', 'spent', 'dollars', 'bucks', 'paid', 'expense', 'expenses'], 'nouns': {'specific': ['lunch', 'coffee', 'taxi', 'phone', 'groceries', 'shoes', 'dinner', 'bus', 'ride', 'bill', 'uber', 'train', 'gas', 'hotel', 'breakfast', 'ferry', 'ticket'], 'generic': ['purchase', 'expense', 'spending']}, 'req_fields': ['amount']},
    {'name': 'shopping', 'keywords': ['shopping', 'list', 'buy', 'shop', 'groceries', 'grocery', 'milk', 'eggs', 'bread', 'soap', 'juice', 'apples', 'butter', 'detergent', 'bought', 'from the store'], 'strong': [], 'nouns': {'specific': ['milk', 'eggs', 'bread', 'soap', 'juice', 'apples', 'butter', 'detergent', 'cheese', 'flour', 'bananas', 'rice', 'pasta', 'cookies', 'tea', 'sugar', 'salt', 'oil', 'vinegar', 'napkins', 'shampoo', 'toothpaste', 'ketchup', 'honey', 'oats', 'yogurt', 'cereal', 'tuna'], 'generic': ['thing', 'stuff', 'item']}, 'req_fields': []},
    {'name': 'contacts', 'keywords': ['contact', 'contacts', 'birthday'], 'strong': [], 'nouns': {'specific': ['pablo', 'lucia', 'ana', 'pedro', 'marta'], 'generic': ['contact']}, 'req_fields': []},
    {'name': 'issues', 'keywords': ['issue', 'issues', 'ticket', 'tickets', 'bug', 'bugs', 'backlog'], 'strong': ['issue', 'issues', 'ticket', 'tickets', 'bug', 'bugs'], 'nouns': {'specific': ['login', 'deploy', 'crash', 'checkout', 'signup'], 'generic': ['issue', 'ticket', 'bug']}, 'req_fields': []},
    {'name': 'invoices', 'keywords': ['invoice', 'invoices', 'billing', 'acme', 'umbrella', 'wayne'], 'strong': ['invoice', 'invoices', 'billing'], 'nouns': {'specific': ['acme', 'umbrella', 'wayne'], 'generic': ['invoice']}, 'req_fields': []},
    {'name': 'crm', 'keywords': ['account', 'accounts', 'deal', 'deals', 'lead', 'leads', 'pipeline', 'client', 'clients', 'globex', 'initech', 'hooli'], 'strong': ['account', 'accounts', 'deal', 'deals', 'lead', 'leads', 'pipeline'], 'nouns': {'specific': ['globex', 'initech', 'hooli'], 'generic': ['account', 'deal']}, 'req_fields': []},
    {'name': 'inventory', 'keywords': ['inventory', 'stock', 'depot', 'supplies', 'cables', 'scanner', 'monitors', 'warehouse'], 'strong': ['inventory', 'stock', 'depot', 'supplies'], 'nouns': {'specific': ['cables', 'scanner', 'monitors', 'routers'], 'generic': ['stock', 'supplies']}, 'req_fields': []},
    {'name': 'books', 'keywords': ['novel', 'novels', 'reading', 'library', 'loan', 'loans', 'iliad', 'odyssey', 'quixote', 'dune', 'fiction'], 'strong': ['novel', 'novels', 'reading', 'library', 'loans'], 'nouns': {'specific': ['dune', 'iliad', 'odyssey', 'quixote', 'martian', 'siren', 'neuromancer', 'foundation', 'hyperion', 'ulysses', 'beowulf', 'hamlet', 'emma', 'persuasion', 'middlemarch'], 'generic': ['novel', 'reading']}, 'req_fields': []},
    {'name': 'meds', 'keywords': ['medication', 'medications', 'meds', 'dose', 'doses', 'pill', 'pills', 'prescription', 'amoxicillin', 'insulin'], 'strong': ['medication', 'meds', 'dose', 'doses', 'prescription'], 'nouns': {'specific': ['amoxicillin', 'insulin', 'ibuprofen', 'metformin', 'loratadine', 'sertraline', 'aspirin', 'melatonin', 'omeprazole', 'voltaren', 'paracetamol', 'antihistamine'], 'generic': ['dose', 'med']}, 'req_fields': ['time']},
    {'name': 'subscriptions', 'keywords': ['subscription', 'subscriptions', 'renewal', 'renewals', 'streaming', 'netflix', 'spotify', 'membership'], 'strong': ['subscription', 'subscriptions', 'renewal'], 'nouns': {'specific': ['netflix', 'spotify'], 'generic': ['subscription']}, 'req_fields': []},
    {'name': 'travel', 'keywords': ['trip', 'trips', 'travel', 'vacation', 'getaway', 'itinerary', 'rome', 'tokyo', 'paris', 'kyoto', 'japan'], 'strong': ['trip', 'trips', 'travel', 'vacation'], 'nouns': {'specific': ['rome', 'tokyo', 'paris', 'kyoto'], 'generic': ['trip']}, 'req_fields': []},
    {'name': 'jobs', 'keywords': ['job', 'jobs', 'role', 'roles', 'application', 'applications', 'backend', 'frontend', 'designer'], 'strong': ['job', 'jobs', 'role', 'roles', 'application', 'applications'], 'nouns': {'specific': ['backend', 'frontend', 'designer', 'engineer'], 'generic': ['role', 'application']}, 'req_fields': []},
    {'name': 'messages', 'keywords': ['message', 'messages', 'memo', 'memos', 'email', 'emails', 'update', 'team', 'quarterly', 'weekly'], 'strong': ['message', 'messages', 'memo', 'memos', 'email', 'emails'], 'nouns': {'specific': ['quarterly', 'weekly', 'status', 'release'], 'generic': ['memo', 'message']}, 'req_fields': []},
    {'name': 'facts', 'keywords': ['remember', 'fact', 'facts', 'preference', 'prefer', 'note that', 'keep in mind', 'my name', 'my sister', 'my brother', 'my mother', 'my father', 'my wife', 'my husband', 'my daughter', 'my son', 'my wifi', 'my allergy', 'my allergies', 'my diet', 'my favorite', 'my favourite', 'my motto', 'my plate', 'my address', 'my email', 'my phone', 'office'], 'strong': ['remember'], 'nouns': {'specific': ['sister', 'brother', 'mother', 'father', 'wife', 'husband', 'partner', 'daughter', 'son', 'name', 'wifi', 'allergy', 'allergies', 'diet', 'favorite', 'favourite', 'motto', 'plate', 'quote', 'address', 'email', 'phone', 'doctor', 'dentist', 'vet', 'teacher', 'neighbor', 'boss', 'car', 'laptop', 'computer', 'birthday', 'anniversary', 'office'], 'generic': ['fact', 'preference', 'note', 'detail']}, 'req_fields': []},
    {'name': 'procedures', 'keywords': ['procedure', 'procedures', 'recipe', 'recipes', 'checklist', 'walkthrough'], 'strong': ['procedure', 'procedures', 'recipe', 'recipes'], 'nouns': {'specific': ['backup', 'restore', 'reset', 'setup', 'install', 'upgrade', 'routine'], 'generic': ['procedure', 'recipe', 'checklist']}, 'req_fields': []},
    {'name': 'orders', 'keywords': ['order', 'orders', 'purchased'], 'strong': ['order', 'orders'], 'nouns': {'specific': ['laptop', 'monitor'], 'generic': ['order']}, 'req_fields': []},
    {'name': 'quotes', 'keywords': ['quote', 'quotes', 'estimate', 'quotation'], 'strong': ['quote', 'quotes', 'estimate'], 'nouns': {'specific': ['website', 'roof'], 'generic': ['quote']}, 'req_fields': []},
    {'name': 'payments', 'keywords': ['payment', 'payments', 'received'], 'strong': ['payment', 'payments'], 'nouns': {'specific': ['invoice', 'retainer'], 'generic': ['payment']}, 'req_fields': []},
    {'name': 'projects', 'keywords': ['project', 'projects', 'milestone'], 'strong': ['project', 'projects'], 'nouns': {'specific': ['website', 'launch'], 'generic': ['project']}, 'req_fields': []},
    {'name': 'employees', 'keywords': ['employee', 'employees', 'staff', 'hire'], 'strong': ['employee', 'employees'], 'nouns': {'specific': ['ana', 'luis'], 'generic': ['employee']}, 'req_fields': []},
    {'name': 'leave', 'keywords': ['leave', 'holidays', 'pto'], 'strong': ['leave', 'holidays'], 'nouns': {'specific': ['ana', 'luis'], 'generic': ['leave']}, 'req_fields': []},
    {'name': 'shipments', 'keywords': ['shipment', 'shipments', 'parcel'], 'strong': ['shipment', 'shipments'], 'nouns': {'specific': ['laptop', 'monitor'], 'generic': ['shipment']}, 'req_fields': []},
    {'name': 'contracts', 'keywords': ['contract', 'contracts', 'agreement'], 'strong': ['contract', 'contracts'], 'nouns': {'specific': ['acme', 'umbrella'], 'generic': ['contract']}, 'req_fields': []},
    {'name': 'assets', 'keywords': ['asset', 'assets', 'equipment'], 'strong': ['asset', 'assets', 'equipment'], 'nouns': {'specific': ['laptop', 'monitor'], 'generic': ['asset']}, 'req_fields': []},
    {'name': 'campaigns', 'keywords': ['campaign', 'campaigns', 'marketing'], 'strong': ['campaign', 'campaigns'], 'nouns': {'specific': ['spring', 'launch'], 'generic': ['campaign']}, 'req_fields': []},
    {'name': 'goals', 'keywords': ['goal', 'goals', 'objective', 'objectives'], 'strong': ['goal', 'goals', 'objective'], 'nouns': {'specific': ['revenue', 'growth'], 'generic': ['goal']}, 'req_fields': []},
]

# Fast lookup used by the generator.
BY_NAME = {t["name"]: t for t in TOOLS}
REQ_FIELDS = {t["name"]: t["req_fields"] for t in TOOLS if t["req_fields"]}
