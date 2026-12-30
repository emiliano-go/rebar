"""Parity cases for the loop stages that api_big_loop.turn() runs today.

Each case is one English message sent in a session, in order. A case group
shares one session so pending writes, confirmations, follow-ups and undo see
the turns that came before them. The expected replies are recorded from the
current big loop (run_parity.py --write) and checked after every extraction step.

Groups map to the stages in docs/loop-stages.md.
"""

GROUPS = [
    ("conversation", [
        "hi", "hello", "hey there", "good morning", "thanks", "thank you",
        "bye", "ok", "who are you", "what can you do", "help", "status",
        "how are you", "what time is it", "tell me a joke",
        "are you there", "good night", "never mind", "that's all", "cool",
    ]),
    ("calculator", [
        "what is 17 plus 26", "12 times 8", "what is 144 divided by 12",
        "calculate 2 to the power of 10", "15 minus 40", "what is 7 * 6 + 2",
        "square root of 81", "what is 1000 / 8", "add 3.5 and 4.25",
        "what is 9 percent of 250", "100 - 37", "what is 5 factorial",
        "what is 2 + 2 * 3", "divide 81 by 9", "what is 3 squared",
    ]),
    ("currency", [
        "convert 100 USD to EUR", "how much is 50 euros in dollars",
        "convert 20 GBP to JPY", "what is 10 USD in CAD",
        "convert 1500 yen to dollars", "change 75 CHF to USD",
        "how many pounds is 200 dollars", "convert 5 AUD to NZD",
        "1000 INR in USD", "convert 42 USD to MXN",
    ]),
    ("records_create", [
        "add 3 eggs to the shopping list", "add milk to the shopping list",
        "add 2 loaves of bread to groceries", "note that I spent 40 dollars on fuel",
        "record a payment of 120 to Ann on 3 March",
        "remember that the office wifi password changes monthly",
        "add a task to call the plumber tomorrow",
        "log a 25 dollar lunch expense today", "add 1200 to income for May",
        "create a contact named Bob with email bob@example.com",
        "add 4 apples and 2 pears to the list", "log 3 hours of work on the website",
        "add dentist appointment on Friday at 10", "record 60 kg as my weight today",
        "add pasta to groceries", "save the recipe name as lemon pie",
        "put 2 bottles of water on the shopping list", "add rent 900 for January",
        "track a 15 dollar subscription for streaming", "add a reminder to renew the car tax",
    ]),
    ("records_query", [
        "what is on my shopping list", "how many eggs do I have",
        "show my expenses", "what did I spend on fuel", "list my tasks",
        "what is my total income for May", "show all contacts",
        "when is my dentist appointment", "how much did I pay Ann",
        "what is my latest weight entry", "show the groceries", "how many tasks are open",
        "what reminders do I have", "total of my lunch expenses",
        "who is Bob", "what is in the list of apples",
    ]),
    ("records_change", [
        "change the eggs on the list to 6", "remove milk from the shopping list",
        "delete the lunch expense", "rename the pie recipe to apple pie",
        "update the rent to 950", "mark the plumber task as done",
        "cancel the dentist appointment", "remove Bob from contacts",
    ]),
    ("confirmations", [
        "add 5 lemons to the shopping list", "confirm",
        "add 6 limes to the shopping list", "yes",
        "add 7 mangos to the shopping list", "no",
        "delete the lemon pie recipe", "cancel",
        "remove milk from the shopping list", "do it",
        "remove milk from the shopping list", "go ahead",
        "add figs to the list", "never mind",
    ]),
    ("follow_ups", [
        "what is 17 plus 26", "more detail", "simpler please", "an example",
        "what is a monad", "more in depth", "say that again", "shorter",
        "and in euros", "what about the second one", "the first one",
    ]),
    ("undo", [
        "add 8 cherries to the shopping list", "undo", "undo that",
        "add 9 melons to the list", "undo the last change",
        "revert the last change", "undo", "undo again",
    ]),
    ("docs_commands", [
        "ingest /nonexistent/parity/archive", "forget the archive",
        "load the documents folder", "index /nonexistent/parity/docs",
        "list my documents", "what documents do you have loaded",
        "forget everything I uploaded", "unload the archive",
    ]),
    ("shell", [
        "show me /nonexistent/parity/notes.txt", "cat /nonexistent/parity/log",
        "list files in /nonexistent/parity", "read /nonexistent/parity/todo.md",
        "show the last bash output", "run ls -la", "run pwd", "run df -h",
        "print the contents of /nonexistent/parity/data.csv",
        "summarize /nonexistent/parity/report.txt",
    ]),
    ("code", [
        "explain this function", "write a python function that adds two numbers",
        "write a function to reverse a string in javascript",
        "fix the bug in this code", "what does this code do",
        "refactor the loop to use a list comprehension",
        "write a unit test for the add function", "review this snippet for bugs",
        "generate a sql query that counts rows in users",
        "convert this python to rust",
    ]),
    ("web", [
        "search the web for the weather in Paris", "google the population of Japan",
        "find the latest python release online", "look up the boiling point of water online",
        "search the web for best laptop 2026", "web search for rust tutorials",
    ]),
    ("definitions", [
        "what is a monad", "define photosynthesis", "what does idempotent mean",
        "what is a hash table", "who was Ada Lovelace", "what is inflation",
        "what does ephemeral mean", "what is a mutex",
    ]),
    ("stock", [
        "price of AAPL", "what is the stock price of MSFT",
        "how many shares of Tesla do I own", "stock quote for NVDA",
        "how much is Google stock",
    ]),
    ("plans", [
        "plan a trip to Rome next week", "make a plan for the move in three steps",
        "schedule the team review for Monday then the retro on Tuesday",
    ]),
    ("memory_questions", [
        "what did I say about the wifi password", "remember what I told you about rent",
        "do I have any notes about the trip", "what did I record last week",
    ]),
    ("compound", [
        "add milk and eggs to the list and what is 2 + 2",
        "add bread to the list, then show the list",
        "what is 3 times 3 and convert 10 USD to EUR",
        "add tea to groceries and remove coffee from groceries",
        "show my expenses and then total them", "add 2 cakes, 3 pies and 4 tarts to the list",
        "list my tasks; add call mom to tasks", "what is 8 plus 1 and 9 minus 2",
        "add salt to the list and confirm", "hi, add honey to the shopping list",
        "please add oats to the list, thanks", "can you add cheese to the shopping list?",
    ]),
    ("pronouns_and_referents", [
        "add a pear to the list", "how many of those do I have", "make it 4",
        "delete it", "what about the milk", "and the eggs too",
        "the same for Bob", "what did we just talk about", "say it in French",
        "that one again", "is it still there", "how about yesterday",
    ]),
    ("greeting_variants", [
        "yo", "good evening", "hi again", "hey, you up?", "what's up",
        "morning!", "thanks a lot", "see you later",
    ]),
    ("questions_open", [
        "why is the sky blue", "how do vaccines work", "is the earth flat",
        "what happened in 1969", "should I learn rust or go", "what year did WWII end",
        "how tall is Everest", "who wrote Hamlet", "is coffee bad for you",
        "what is the capital of Australia", "how far is the moon", "why do cats purr",
    ]),
]


def messages():
    """Every (group, message) in order. Sessions are per group."""
    for group, items in GROUPS:
        for text in items:
            yield group, text


def total():
    return sum(len(items) for _, items in GROUPS)
