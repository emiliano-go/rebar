"""Synthetic documents and questions for calibrating and testing the chooser. All invented.

Calibration ("dev") and test use different topics. Each document states some of its topic's
facts; questions about the others have no answer. Later sentences refer back ("It ...").
"""
from __future__ import annotations

import json
import random
from pathlib import Path

PARAPHRASES = Path(__file__).with_name("paraphrases.json")

NAMES = ["Ana", "Marta", "Joao", "Priya", "Sam", "Lucia", "Ken", "Omar", "Ines", "Tom"]
PLACES = ["Porto", "Leeds", "Braga", "Lyon", "Turin", "Graz", "Cork", "Gent"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "3 May", "14 June", "2 July"]


def _value(kind, rng):
    return {"money": f"{rng.randrange(12, 900)} euros", "time": f"{rng.randrange(7, 21)}:{rng.choice(['00', '15', '30', '45'])}",
            "date": rng.choice(DAYS), "name": rng.choice(NAMES), "place": rng.choice(PLACES),
            "count": str(rng.randrange(2, 60)), "room": f"Room {rng.randrange(1, 40)}"}[kind]


# topic: (opening sentence, [(value kind, statement, [questions])])
DEV = {
    "invoice": ("Invoice {id} is from {name}.", [
        ("money", "The amount is {v}.", ["How much is invoice {id}?", "What is the total of invoice {id}?"]),
        ("date", "It is due on {v}.", ["When is invoice {id} due?", "What is the due date of invoice {id}?"]),
        ("name", "It was approved by {v}.", ["Who approved invoice {id}?", "Who signed off invoice {id}?"]),
        ("count", "It lists {v} items.", ["How many items are on invoice {id}?"]),
        ("place", "The goods were sent to {v}.", ["Where were the goods on invoice {id} sent?"])]),
    "flight": ("Flight {id} is booked for {name}.", [
        ("time", "It leaves at {v}.", ["What time does flight {id} leave?", "When does {id} depart?"]),
        ("place", "It lands in {v}.", ["Where does flight {id} land?", "What is the destination of {id}?"]),
        ("count", "The gate is number {v}.", ["Which gate does flight {id} use?"]),
        ("money", "The ticket cost {v}.", ["How much was the ticket for {id}?"]),
        ("date", "The trip is on {v}.", ["What day is flight {id}?"])]),
    "meeting": ("The {id} review is run by {name}.", [
        ("room", "It takes place in {v}.", ["Where is the {id} review?", "Which room is the {id} review in?"]),
        ("time", "It starts at {v}.", ["What time does the {id} review start?"]),
        ("date", "It is on {v}.", ["What day is the {id} review?"]),
        ("count", "There are {v} people invited.", ["How many people are invited to the {id} review?"]),
        ("name", "The notes are taken by {v}.", ["Who takes notes at the {id} review?"])]),
    "warranty": ("Your {id} router was bought from a shop in {place}.", [
        ("date", "Its warranty ends on {v}.", ["When does the warranty on the {id} router end?"]),
        ("money", "It cost {v}.", ["What did the {id} router cost?"]),
        ("count", "It has {v} months of cover.", ["How many months of cover does the {id} router have?"]),
        ("name", "Repairs are handled by {v}.", ["Who repairs the {id} router?"]),
        ("time", "The help line closes at {v}.", ["What time does the help line for the {id} router close?"])]),
}
CALIB = {
    "parcel": ("Parcel {id} is addressed to {name}.", [
        ("count", "It contains {v} boxes.", ["How many boxes are in parcel {id}?", "How many boxes does parcel {id} contain?"]),
        ("money", "The postage was {v}.", ["How much was the postage for parcel {id}?", "What did postage cost for {id}?"]),
        ("date", "It arrived on {v}.", ["When did parcel {id} arrive?", "What day did {id} arrive?"]),
        ("name", "It was sent by {v}.", ["Who sent parcel {id}?", "Who posted {id}?"]),
        ("place", "It was posted from {v}.", ["Where was parcel {id} posted from?", "Which place did {id} come from?"])]),
    "library": ("Library card {id} belongs to {name}.", [
        ("count", "It allows {v} books.", ["How many books does card {id} allow?", "How many books can card {id} borrow?"]),
        ("date", "It expires on {v}.", ["When does card {id} expire?", "What is the expiry date of card {id}?"]),
        ("name", "It was issued by {v}.", ["Who issued card {id}?", "Which librarian issued card {id}?"]),
        ("place", "It can be used at {v}.", ["Where can card {id} be used?", "Which library accepts card {id}?"]),
        ("money", "The replacement fee is {v}.", ["How much is a replacement for card {id}?", "What does replacing card {id} cost?"])]),
    "event": ("Event {id} is organised by {name}.", [
        ("time", "It starts at {v}.", ["What time does event {id} start?", "When does event {id} begin?"]),
        ("date", "It takes place on {v}.", ["When is event {id}?", "What day is event {id} held?"]),
        ("place", "It is held in {v}.", ["Where is event {id} held?", "Which room is event {id} in?"]),
        ("count", "It has {v} seats.", ["How many seats does event {id} have?", "How many people can attend event {id}?"]),
        ("name", "The host is {v}.", ["Who hosts event {id}?", "Who is hosting event {id}?"])]),
    "subscription": ("Subscription {id} is for {name}.", [
        ("money", "It costs {v} each month.", ["How much does subscription {id} cost?", "What is the monthly price of {id}?"]),
        ("date", "It renews on {v}.", ["When does subscription {id} renew?", "What is the renewal date for {id}?"]),
        ("count", "It includes {v} devices.", ["How many devices does subscription {id} include?", "How many devices can use {id}?"]),
        ("name", "It was started by {v}.", ["Who started subscription {id}?", "Who opened subscription {id}?"]),
        ("place", "It is billed from {v}.", ["Where is subscription {id} billed from?", "Which place bills {id}?"])]),
}
TEST = {
    "delivery": ("Order {id} was placed by {name}.", [
        ("date", "It arrives on {v}.", ["When will order {id} arrive?", "What day is order {id} coming?"]),
        ("money", "The shipping fee is {v}.", ["How much is shipping for order {id}?"]),
        ("name", "The courier is {v}.", ["Who is delivering order {id}?"]),
        ("count", "There are {v} parcels in it.", ["How many parcels are in order {id}?"]),
        ("place", "It ships from {v}.", ["Where does order {id} ship from?"])]),
    "clinic": ("The {id} clinic is where {name} is registered.", [
        ("time", "It opens at {v}.", ["What time does the {id} clinic open?"]),
        ("room", "Blood tests are done in {v}.", ["Where are blood tests done at the {id} clinic?"]),
        ("name", "The head doctor is {v}.", ["Who is the head doctor at the {id} clinic?"]),
        ("money", "A first visit costs {v}.", ["How much is a first visit at the {id} clinic?"]),
        ("date", "The next free slot is {v}.", ["When is the next free slot at the {id} clinic?"])]),
    "course": ("The {id} course is taken by {name}.", [
        ("money", "The fee is {v}.", ["What is the fee for the {id} course?"]),
        ("date", "It begins on {v}.", ["When does the {id} course begin?"]),
        ("count", "It has {v} lessons.", ["How many lessons are in the {id} course?"]),
        ("name", "The teacher is {v}.", ["Who teaches the {id} course?"]),
        ("place", "It is held in {v}.", ["Which city is the {id} course held in?"])]),
    "rental": ("The {id} flat is let to {name}.", [
        ("money", "The monthly rent is {v}.", ["What is the rent for the {id} flat?"]),
        ("money", "The deposit was {v}.", ["How much was the deposit on the {id} flat?"]),
        ("date", "The lease ends on {v}.", ["When does the lease on the {id} flat end?"]),
        ("name", "The landlord is {v}.", ["Who is the landlord of the {id} flat?"]),
        ("count", "It has {v} windows.", ["How many windows does the {id} flat have?"])]),
}


def make(split: str, n: int, seed: int, asked: str = "", layout: str = " "):
    """[(question, [documents], gold sentences or [])]

    `asked`: "en" or "es" takes the question from paraphrases.json instead of the template
    (only templates that have one). `layout`: what separates the sentences of a document."""
    topics = DEV if split == "dev" else CALIB if split == "calib" else TEST
    rng = random.Random(seed)
    reworded = json.loads(PARAPHRASES.read_text()) if asked else {}

    def document(topic):
        opening, facts = topics[topic]
        key = f"{rng.choice('ABCDEFG')}{rng.randrange(10, 99)}"
        chosen = rng.sample(range(len(facts)), 3)
        said = {i: facts[i][1].format(v=_value(facts[i][0], rng)) for i in chosen}
        text = layout.join([opening.format(id=key, name=rng.choice(NAMES), place=rng.choice(PLACES))] + [said[i] for i in chosen])
        return key, facts, said, text

    out = []
    while len(out) < n:
        names = rng.sample(sorted(topics), 3)
        docs = [document(t) for t in names]
        key, facts, said, _ = docs[0]
        i = rng.randrange(len(facts))
        template = rng.choice(facts[i][2])
        if asked:
            others = reworded.get(template, {}).get(asked)
            if not others:
                continue
            template = rng.choice(others)
        question = template.format(id=key)
        texts = [d[3] for d in docs]
        rng.shuffle(texts)
        out.append((question, texts, [said[i]] if i in said else []))
    return out
