"""Messages written by hand to examine the message-kind head. Never trained on, never tuned against.

Written before the head was first trained. A line may carry the message before it: "before >> message".
"""
EXAM = {
"change": """
add dentist tuesday at 4
paid 62 for petrol yesterday
put olive oil on the shopping list
my landlord is called Hugh Barrow
cancel the plumber on thursday
move standup to 11
the gym is now 29 a month
Can you save that my shoe size is 43?
finished the tax return
delete the old broadband invoice
remind me to water the plants every sunday
bought the batteries
note for priya: prefers calls after lunch
took my ibuprofen at 9
applied for the baker job today
theres 6 lightbulbs in the garage
rename the kitchen project to loft project
invoice 204 has been paid
Tom's birthday is 3 march
holiday booked 4 to 11 august
could you put me down for yoga on friday evening
i owe dave 20 quid
parcel for lena went out with dhl this morning
change the amount to 18
new contact, Yusuf Demir, lives in Izmir
what's on my list today? >> cross off the first one
when is the review with Dana? >> push it back an hour
forget what i said about the boat
mark chapter one as read
the deadline for the report moved to monday
""",
"ask": """
what did i spend on petrol
who is my landlord
whats left on the shopping list
do i have anything on thursday
when does the gym renew
show me unpaid invoices
how much have i spent this month
Which books haven't I finished?
where did i put the lightbulbs
have i taken my ibuprofen today
list my job applications
what is Tom's birthday
any parcels still on the way
what do i owe dave
whats my shoe size
how many contacts live in izmir
total of my subscriptions
who's assigned to the login bug
did i already pay the electrician
what's the biggest deal we have open
what do you have on priya
am i free friday evening
which contracts run out this spring
read me my notes about the loft
who is my landlord >> and his phone number?
what did i spend on petrol >> and last month?
is there milk on the list
when did i last see the physio
what approvals are waiting for me
my reminders please
""",
"compute": """
what is 18% of 240
split 96 between 5 of us
how many days until christmas
if the gym is 29 a month what is that a year
how long have i lived here if i moved in march 2018
add vat at 21 percent to 350
how much more is the gym than netflix
45 minutes a day for 3 weeks, how many hours is that
12 x 14
how old will tom be in 2040
i earn 2400 and rent is 950, whats left
convert 30 miles to km
how many weeks between 4 may and 19 july
7 boxes at 3.75 each
tip 12% on 48.60
average of 14, 19 and 27
if i pay 80 a week when is the 1200 paid off
how much did i overspend if my budget was 300
what's a third of my rent
the shirt was 60 and is now 42, what discount is that
two tablets a day, how long do 56 last
200 euros in pounds
what is 18% of 240 >> and with 25%?
what is 5 squared plus 9
how many days between my trip and my birthday
what would three gym memberships cost
square root of 529
monthly payment on 9000 over 3 years at 6 percent
who is older, tom or priya
how much do i need to save each month for 1500 by june
""",
"lookup": """
what is the capital of mongolia
who wrote the master and margarita
how do vaccines work
what does the lease say about pets
when was the eiffel tower built
why is the sea salty
which clause covers late payment
who won the 2018 world cup
search the web for the new train timetable
what does photosynthesis mean
how tall is k2
what happens to noah after the flood
latest news about the mars rover
how do i descale a kettle
according to the manual, what does error 7 mean
difference between a list and a tuple
is the london museum open on mondays
weather in oslo right now
what is a mortgage
who is the notice period for in the contract
what are the side effects of ibuprofen
how many bones does a shark have
look up reviews of the fairphone online
what is the price of gold today
does the report mention any risks
who is the prime minister of japan
how tall is k2 >> and everest?
explain how a heat pump works
what language do they speak in andorra
did the agreement include a warranty
""",
"clock": """
what time is it
whats the date
what day is it today
time?
is it tuesday today
what's the time right now please
what year are we in
which month is it
tell me todays date
what date was yesterday
what day is it tomorrow
have you got the time on you
do you know what day it is
current time
what time is it >> and the date?
""",
"chat": """
hello
good morning!
cheers, much appreciated
how are you today
who are you
what can you do for me
are you a real person
do you keep my data private
im so tired today
haha nice one
ok great
what have we been talking about
can you explain that more simply
sorry, i didnt mean that
goodnight
how do i get started here
that was really helpful
you got that wrong
hey there
what's your name
i dont understand your answer
who made you
are my details sent anywhere
never mind
repeat your last answer
bye for now
what sort of things can i ask
im bored
nice to meet you
can you talk like a normal person
""",
"read": """
read the file ~/docs/lease.pdf
load the folder /home/me/manuals
open report.docx and go through it
index everything in ./papers
here is my contract: ~/contract.txt, take it in
import the pdfs from downloads
can you read notes.md for me
add the documents in /srv/shared/policies
use the files in ~/thesis
go through /tmp/minutes.txt
please load my cv from ~/cv.pdf
read all the text files in this folder: ~/letters
scan the folder /data/books so i can ask about it
pull in handbook.pdf
have a read of ~/recipes/bread.txt
""",
"cannot": """
order me a pizza
turn off the bedroom light
play some jazz
will i win the lottery
call my mum for me
book me a taxi to the airport
which colour is the nicest
should i leave my wife
write a fake doctors note for work
who will win the next election
turn the volume down
post this on facebook
what am i thinking right now
buy 10 shares of apple
unlock the front door
is my boss lying to me
what will petrol cost next year
does she love me
start the washing machine
pick my lottery numbers
hack into my ex's email
which religion is right
print this page
how many people will come to my party
transfer 500 to my savings account
what will the weather be on my wedding day next year
is pineapple on pizza good
take a photo
am i a good person
set the thermostat to 20
""",
# written on 30 Dec 2026, before the head was first trained on this kind
"write": """
draft a note for the neighbours about the lift being out of order
write a short speech for my brother's wedding
could you help me word a message to my ex about picking up the boxes
make this sound less angry: I already told you twice where the key is
correct my english: she have went to the dentist since two hours
shorten this: we regret to inform everyone that the pool will stay closed for the whole of August because of repairs
a haiku about fog please
need a caption for a photo of my sourdough
turn this into something I can send my boss: not coming in, back is killing me
Write a cover letter for a job at a bookshop
write something nice for Marta's leaving card
how would you put this politely: your music is too loud
two sentences to introduce me at the chess club
come up with an out of office message for next week
write a listing for a used canoe, 4 metres, green, 150 euros
make this more formal: hey, got your thing, looks fine
say it in simpler words: the aforementioned premises shall be vacated forthwith
write a bedtime story about a snail
can you compose a text inviting Joel to dinner
tidy up this sentence: the dog what I seen was bigger then mine
i need an apology to a customer whose parcel got lost
write a toast for grandma turning 90
give me a polite no to a party invitation
put this in one line: the shop opens at nine on weekdays and at ten on saturdays but not on sundays
write a review of a cafe with great cake and slow service
make up a limerick about a cat called Biscuit
help me say sorry to Nadia for missing her concert
rephrase: I don't want to do that
write a reminder for the team to fill in their hours
a thank you message to the nurses on ward 6
""",
}
KINDS = tuple(EXAM)


def rows() -> list[tuple[str, str, str]]:
    """(message, the message before it, kind)."""
    out = []
    for kind, block in EXAM.items():
        for line in block.strip().split("\n"):
            before, _, said = line.rpartition(" >> ")
            out.append((said, before, kind))
    return out


# written on 30 Dec 2026 after the first training on "write", before any data for the shape was made: that
# training had been examined on the lines above, so these are the ones that count for it
FRESH = {
"write": """
soften this: we are not lending you the van again
make it sound professional: sorry, forgot to attach the thing
fix the spelling: definately seperate the wite socks
in fewer words: at this point in time we are unable to offer you a place on the course you applied for
can you polish this up: I bought eleven chairs and they was all wobbly
say this nicely: nobody liked your soup
turn this into a proper sentence: meeting tues moved room 4 bring laptops
rewrite in a cheerful tone: the library closes early on Fridays
translate into plain words: remuneration shall be disbursed quarterly
is there a kinder way to say this: you sing out of tune
expand this into a paragraph: hiking, rain, got lost, laughed a lot
a farewell note for our caretaker
three lines about the sea at night
an invitation for a pottery evening
get well soon message for uncle Pete
draft an answer to a client who wants a refund
can you do me a short bio for the choir website
write to the council about the broken street lamp
compose a birthday rhyme for a six year old
what could I write in a sympathy card
""",
"change": """
note: spare fuse is behind the toaster
save this: Lena takes oat milk
remember: bins go out on Wednesday
write this down: paid 18 for the parking
put this on my list: buy a new mop
for my notes: the attic key is the small brass one
keep this for later: gallery opens at 11
write down that Omar owes me 30
""",
"lookup": """
quick question: how tall is Kilimanjaro
look this up: when was the zip invented
tell me: which planet has the most moons
search for: how to bleed a radiator
""",
}


def fresh() -> list[tuple[str, str, str]]:
    return [(line, "", kind) for kind, block in FRESH.items() for line in block.strip().split("\n")]


# written on 30 Dec 2026 after the second training, before any data for its shape: what is wanted is only
# named, with no verb, beside things to save that are only named too
NAMED = {
"write": """
a goodbye card for the lifeguard
two verses for a christening
an apology to the bus driver
a sign for the shop window, closed until Monday
job ad for a part time baker
a cheeky slogan for a barber
congratulations to Ines on the new house
a letter to the school about the broken gate
quick reply to an angry guest
a story about a lost umbrella
an eulogy for our old dog
subject line for an email about late parcels
""",
"change": """
haircut thursday at five
two bags of cement, 14 euros
a new lamp for the hallway
swimming lesson for Tom on Monday
card for the lifeguard, 3 euros
letter to the school posted this morning
birthday party for Ines on the 9th
stamps, envelopes, glue
""",
"ask": """
my bills from last month
the letters I noted for May
""",
}


def named() -> list[tuple[str, str, str]]:
    return [(line, "", kind) for kind, block in NAMED.items() for line in block.strip().split("\n")]
