"""General English and schema lexicons shared by the readers."""
from core_py.shared import (CREATE_VERBS, DELETE_VERBS, EDIT_VERBS,
                            QUERY_VERBS, WEEKDAY_NAMES)
UNIT_FAMILIES = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'UNIT_FAMILIES')


MEDIA_HEADS = (
    "song", "track", "tune", "album", "single", "melody", "symphony",
    "music", "artist", "band", "singer", "movie", "film", "show", "series",
    "saga", "book", "novel", "textbook", "game", "picture", "painting",
    "playlist", "station", "podcast", "episode", "video", "work", "story",
)

# A place a reservation is made at: the head noun of the venue phrase.
VENUE_HEADS = (
    "restaurant", "bar", "tavern", "bistro", "cafe", "café", "joint",
    "diner", "pub", "grill", "kitchen", "eatery", "spa", "cinema",
    "theater", "theatre", "hotel", "museum", "park", "house", "place",
    "hall", "club", "lounge",
)

# Heads that name the shape of an answer rather than a thing ("the movie
# schedule", "a list"): they make a type phrase with a modifier in front.
SHAPE_HEADS = ("schedule", "list", "menu", "catalog", "catalogue", "type",
               "details", "information", "info", "status", "times", "time",
               "showtimes", "showtime")

# Weather conditions a forecast can be asked about.
WEATHER_WORDS = (
    "rain", "rainy", "raining", "snow", "snowy", "snowing", "fog", "foggy",
    "storm", "stormy", "sunny", "sunshine", "cloudy", "clouds", "overcast",
    "clear", "windy", "wind", "humid", "humidity", "drizzle", "thunder",
    "hail", "mist", "freezing", "warm", "cold", "hot", "cool",
)

# A quality someone sorts results by ("the best bistro", "the top fifty").
SUPERLATIVES = (
    "best", "worst", "cheapest", "closest", "nearest", "newest", "oldest",
    "top", "good", "great", "popular", "highest", "lowest", "finest",
    "favorite", "favourite", "latest", "biggest", "smallest", "most",
)

# Words that lead a request rather than name its object: stripped from the
# front of a capitalized run before it is read as a title.
_TITLE_LEAD = set(CREATE_VERBS) | set(QUERY_VERBS) | set(EDIT_VERBS) \
    | set(DELETE_VERBS) | set("""
    can could would will please want need like looking look
    find get show see play watch read rate book add give tell what when
    where who which how
    """.split())

_DETERMINERS = {"the", "a", "an", "my", "your", "our", "his", "her",
                "their", "this", "that", "these", "those", "any", "some"}

_POSSESSIVE = ("my", "our", "your", "his", "her", "their", "its")

_US_STATES = frozenset("""
alabama alaska arizona arkansas california colorado connecticut delaware
florida georgia hawaii idaho illinois indiana iowa kansas kentucky louisiana
maine maryland massachusetts michigan minnesota mississippi missouri montana
nebraska nevada new-hampshire new-jersey new-mexico new-york north-carolina
north-dakota ohio oklahoma oregon pennsylvania rhode-island south-carolina
south-dakota tennessee texas utah vermont virginia washington west-virginia
wisconsin wyoming
""".replace("-", " ").split())
_US_STATE_ABBR = frozenset("""
al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms mo
mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy
dc pr vi mp gu as
""".split())

_MONTHS = ("january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december")
_MONTH_RE = ("jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may"
             "|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?"
             "|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_WD_RE = "|".join(WEEKDAY_NAMES)
_HOUR_WORD_RE = ("zero|one|two|three|four|five|six|seven|eight|nine|ten"
                 "|eleven|twelve")

#: Every unit word the binder knows, longest first (regex alternation).
_UNIT_WORD_ALT = "|".join(sorted(
    {w for words in UNIT_FAMILIES.values() for w in words},
    key=len, reverse=True))

_NP_CONNECT = {"and", "the", "of", "at", "in", "a", "an", "de", "la", "le",
               "&", "my", "your", "our", "his", "her", "their", "s"}
_NP_BREAK = {"to", "onto", "into", "from", "for", "under", "over", "with",
             "by", "on", "please", "add", "play", "put", "queue", "include",
             "get", "find", "show", "give", "tell", "book", "rate", "search"}
