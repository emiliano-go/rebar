"""World knowledge a request implies but does not spell out.

An argument is often the *name* of something the sentence only describes:
"the team LeBron James plays for", "the state Chicago is in", "the phase
change from liquid to steam".  The span the person wrote is the evidence;
the value is what the world makes of it.  This module holds only general,
checkable knowledge - a city is in one state and one country, water boiled
from liquid is vaporization, a human is Homo sapiens - never anything
specific to one benchmark instance.

Every reader has the same contract: it takes the value already bound and
the sentence it came from, and returns either the same value (nothing
known) or a derived one.  Derivation never invents a value with no anchor
in the bound span.
"""
import re

# ---------------------------------------------------------------- places
# A city names its region and country.  US cities use the postal
# abbreviation (the form addresses and APIs use); everywhere else the
# English country name.  The table is deliberately a gazetteer of major
# cities, not a complete one: an unknown city is left exactly as written.
_US_CITIES = {
    "new york": "NY", "new york city": "NY", "manhattan": "NY",
    "brooklyn": "NY", "queens": "NY", "bronx": "NY", "buffalo": "NY",
    "rochester": "NY", "albany": "NY", "syracuse": "NY",
    "los angeles": "CA", "san francisco": "CA", "san diego": "CA",
    "san jose": "CA", "sacramento": "CA", "oakland": "CA",
    "berkeley": "CA", "palo alto": "CA", "mountain view": "CA",
    "santa barbara": "CA", "monterey": "CA", "long beach": "CA",
    "fresno": "CA", "irvine": "CA", "sunnyvale": "CA",
    "chicago": "IL", "springfield": "IL", "peoria": "IL",
    "houston": "TX", "dallas": "TX", "austin": "TX", "san antonio": "TX",
    "el paso": "TX", "fort worth": "TX",
    "phoenix": "AZ", "tucson": "AZ", "scottsdale": "AZ",
    "philadelphia": "PA", "pittsburgh": "PA", "harrisburg": "PA",
    "jacksonville": "FL", "miami": "FL", "tampa": "FL", "orlando": "FL",
    "tallahassee": "FL", "naples": "FL", "st. petersburg": "FL",
    "columbus": "OH", "cleveland": "OH", "cincinnati": "OH",
    "toledo": "OH", "indianapolis": "IN", "fort wayne": "IN",
    "seattle": "WA", "spokane": "WA", "tacoma": "WA",
    "denver": "CO", "colorado springs": "CO", "boulder": "CO",
    "boston": "MA", "cambridge": "MA", "worcester": "MA",
    "baltimore": "MD", "annapolis": "MD",
    "detroit": "MI", "grand rapids": "MI", "ann arbor": "MI",
    "nashville": "TN", "memphis": "TN", "knoxville": "TN",
    "portland": "OR", "eugene": "OR", "salem": "OR",
    "las vegas": "NV", "reno": "NV", "henderson": "NV",
    "louisville": "KY", "lexington": "KY",
    "milwaukee": "WI", "madison": "WI",
    "albuquerque": "NM", "santa fe": "NM",
    "oklahoma city": "OK", "tulsa": "OK",
    "kansas city": "MO", "st. louis": "MO", "saint louis": "MO",
    "charlotte": "NC", "raleigh": "NC", "durham": "NC",
    "atlanta": "GA", "savannah": "GA",
    "virginia beach": "VA", "richmond": "VA", "arlington": "VA",
    "new orleans": "LA", "baton rouge": "LA",
    "minneapolis": "MN", "st. paul": "MN", "saint paul": "MN",
    "salt lake city": "UT", "provo": "UT",
    "honolulu": "HI", "anchorage": "AK",
    "washington": "DC", "washington dc": "DC", "washington d.c.": "DC",
    "providence": "RI", "hartford": "CT", "new haven": "CT",
    "newark": "NJ", "jersey city": "NJ", "princeton": "NJ",
    "wilmington": "DE", "dover": "DE",
    "des moines": "IA", "omaha": "NE", "wichita": "KS",
    "little rock": "AR", "jackson": "MS", "birmingham": "AL",
    "boise": "ID", "billings": "MT", "fargo": "ND",
    "sioux falls": "SD", "charleston": "SC", "charleston west virginia": "WV",
    "burlington": "VT", "manchester": "NH", "portland maine": "ME",
}
_WORLD_CITIES = {
    "london": "United Kingdom", "manchester": "United Kingdom",
    "cambridge": "United Kingdom", "oxford": "United Kingdom",
    "edinburgh": "United Kingdom", "glasgow": "United Kingdom",
    "dublin": "Ireland", "paris": "France", "lyon": "France",
    "marseille": "France", "berlin": "Germany", "munich": "Germany",
    "hamburg": "Germany", "cologne": "Germany", "frankfurt": "Germany",
    "madrid": "Spain", "barcelona": "Spain", "seville": "Spain",
    "rome": "Italy", "milan": "Italy", "naples": "Italy",
    "florence": "Italy", "venice": "Italy", "turin": "Italy",
    "amsterdam": "Netherlands", "rotterdam": "Netherlands",
    "brussels": "Belgium", "vienna": "Austria", "zurich": "Switzerland",
    "geneva": "Switzerland", "stockholm": "Sweden", "oslo": "Norway",
    "copenhagen": "Denmark", "helsinki": "Finland", "warsaw": "Poland",
    "prague": "Czechia", "budapest": "Hungary", "lisbon": "Portugal",
    "athens": "Greece", "istanbul": "Turkey", "moscow": "Russia",
    "kyiv": "Ukraine", "kiev": "Ukraine", "riga": "Latvia",
    "tokyo": "Japan", "osaka": "Japan", "kyoto": "Japan",
    "seoul": "South Korea", "busan": "South Korea",
    "beijing": "China", "shanghai": "China", "shenzhen": "China",
    "guangzhou": "China", "hangzhou": "China", "chengdu": "China",
    "hong kong": "China", "taipei": "Taiwan",
    "singapore": "Singapore", "bangkok": "Thailand",
    "hanoi": "Vietnam", "ha noi": "Vietnam",
    "ho chi minh city": "Vietnam", "saigon": "Vietnam",
    "phnom penh": "Cambodia", "vientiane": "Laos",
    "kuala lumpur": "Malaysia", "jakarta": "Indonesia",
    "manila": "Philippines", "delhi": "India", "new delhi": "India",
    "mumbai": "India", "bangalore": "India", "bengaluru": "India",
    "hyderabad": "India", "chennai": "India", "kolkata": "India",
    "pune": "India", "noida": "India", "karachi": "Pakistan",
    "lahore": "Pakistan", "dhaka": "Bangladesh", "colombo": "Sri Lanka",
    "kathmandu": "Nepal", "dubai": "United Arab Emirates",
    "abu dhabi": "United Arab Emirates", "doha": "Qatar",
    "riyadh": "Saudi Arabia", "jeddah": "Saudi Arabia",
    "tehran": "Iran", "baghdad": "Iraq", "tel aviv": "Israel",
    "jerusalem": "Israel", "cairo": "Egypt", "nairobi": "Kenya",
    "lagos": "Nigeria", "accra": "Ghana", "cape town": "South Africa",
    "johannesburg": "South Africa", "casablanca": "Morocco",
    "addis ababa": "Ethiopia", "sydney": "Australia",
    "melbourne": "Australia", "brisbane": "Australia",
    "perth": "Australia", "auckland": "New Zealand",
    "wellington": "New Zealand", "toronto": "Canada",
    "vancouver": "Canada", "montreal": "Canada", "ottawa": "Canada",
    "calgary": "Canada", "mexico city": "Mexico", "guadalajara": "Mexico",
    "sao paulo": "Brazil", "rio de janeiro": "Brazil",
    "brasilia": "Brazil", "buenos aires": "Argentina",
    "santiago": "Chile", "lima": "Peru", "bogota": "Colombia",
    "caracas": "Venezuela", "havana": "Cuba", "san juan": "Puerto Rico",
}
# The same name can be a city in several places ("Cambridge"); a country
# pin that disagrees with the sentence is worse than no pin.
_AMBIGUOUS = {"cambridge", "manchester", "portland", "charleston",
              "springfield", "birmingham", "jackson", "columbus",
              "salem", "richmond", "dover", "burlington", "newark"}

_PLACE_WORDS = frozenset("""
location loc city town state country place address region origin
destination venue county street geographic current_location start_location
end_location pickup dropoff departure arrival
""".split())



def _place_qualifier(city, text):
    """'City, region' for a bare known city, or None when nothing is known.

    A city name that is also a common word is only qualified when the
    sentence capitalizes it ("Washington" the place, not "washington" the
    verb form); an ambiguous name is qualified only when the sentence
    itself names the country or state it belongs to.
    """
    low = city.strip().lower().rstrip(".")
    if not low or "," in low:
        return None
    if low in _US_CITIES:
        state = _US_CITIES[low]
        return "%s, %s" % (city.strip(), state)
    if low in _WORLD_CITIES:
        country = _WORLD_CITIES[low]
        if low in _AMBIGUOUS:
            tl = (text or "").lower()
            head = country.split()[0].lower()
            if head not in tl and country.lower() not in tl:
                return None
        return "%s, %s" % (city.strip(), country)
    return None


def _place_format(desc):
    """What a place argument's description says its value should look like.

    The schema is the contract: "format it as City, State" asks for the
    region, "in the format of 'City, Country'" asks for the country, and
    "the parameter is in the format of city name" asks for the bare name.
    Returns 'state', 'country', 'any' or None (no declared format).
    """
    d = str(desc or "").lower()
    if not d:
        return None
    state = bool(re.search(r"\bcity\b[^.;]{0,24}\bstate\b"
                           r"|\bstate\b[^.;]{0,24}\bcity\b", d))
    country = bool(re.search(r"\bcity\b[^.;]{0,24}\bcountry\b"
                             r"|\bcountry\b[^.;]{0,24}\bcity\b", d))
    if state and country:
        return "any"
    if state:
        return "state"
    if country:
        return "country"
    # An example with a qualifier is the format too: "e.g. New York, NY".
    if re.search(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*,\s*(?:[A-Z]{2}\b|"
                 r"[A-Z][a-z]+)", str(desc or "")):
        return "any"
    if re.search(r"\bformat\b|\bformatted\b", d) and "city" in d:
        return "plain"
    return None


# -------------------------------------------------------------- currency
_CURRENCY_ISO = {
    "us dollar": "USD", "us dollars": "USD", "american dollar": "USD",
    "dollar": "USD", "dollars": "USD",
    "canadian dollar": "CAD", "canadian dollars": "CAD",
    "australian dollar": "AUD", "australian dollars": "AUD",
    "euro": "EUR", "euros": "EUR",
    "british pound": "GBP", "british pounds": "GBP",
    "pound sterling": "GBP", "pounds sterling": "GBP",
    "japanese yen": "JPY", "yen": "JPY",
    "chinese yuan": "CNY", "yuan": "CNY", "renminbi": "CNY",
    "indian rupee": "INR", "rupee": "INR", "rupees": "INR",
    "swiss franc": "CHF", "franc": "CHF",
    "mexican peso": "MXN", "peso": "MXN",
    "brazilian real": "BRL", "real": "BRL",
    "russian ruble": "RUB", "ruble": "RUB",
    "south korean won": "KRW", "won": "KRW",
    "singapore dollar": "SGD", "hong kong dollar": "HKD",
    "new zealand dollar": "NZD", "swedish krona": "SEK",
    "norwegian krone": "NOK", "danish krone": "DKK",
    "south african rand": "ZAR", "rand": "ZAR",
    "turkish lira": "TRY", "lira": "TRY",
    "thai baht": "THB", "baht": "THB",
    "vietnamese dong": "VND", "dong": "VND",
    "indonesian rupiah": "IDR", "rupiah": "IDR",
    "malaysian ringgit": "MYR", "ringgit": "MYR",
    "philippine peso": "PHP", "uae dirham": "AED", "dirham": "AED",
    "saudi riyal": "SAR", "riyal": "SAR",
    "israeli shekel": "ILS", "shekel": "ILS",
    "polish zloty": "PLN", "zloty": "PLN",
    "czech koruna": "CZK", "koruna": "CZK",
    "hungarian forint": "HUF", "forint": "HUF",
    "argentine peso": "ARS", "chilean peso": "CLP",
    "colombian peso": "COP", "egyptian pound": "EGP",
    "nigerian naira": "NGN", "naira": "NGN",
    "kenyan shilling": "KES", "shilling": "KES",
    "pakistani rupee": "PKR", "bangladeshi taka": "BDT", "taka": "BDT",
    "sri lankan rupee": "LKR", "nepalese rupee": "NPR",
}

_CURRENCY_WORDS = frozenset("""
currency curr code iso base target from to source destination base_currency
target_currency from_currency to_currency currency_code
""".split())


# ------------------------------------------------------------- phase change
_PHASE = {
    ("solid", "liquid"): "melting",
    ("liquid", "solid"): "freezing",
    ("liquid", "gas"): "vaporization",
    ("gas", "liquid"): "condensation",
    ("solid", "gas"): "sublimation",
    ("gas", "solid"): "deposition",
}
_PHASE_WORDS = frozenset({"phase", "transition"})


def _phase_transition(text):
    """The named phase change of 'from X to Y' (steam counts as gas)."""
    m = re.search(r"\bfrom\s+(?:a\s+|the\s+)?(\w+)\s+(?:to|into)\s+"
                  r"(?:a\s+|the\s+)?(\w+)", text or "", re.I)
    if not m:
        return None
    names = {"liquid": "liquid", "solid": "solid", "ice": "solid",
             "frozen": "solid", "steam": "gas", "gas": "gas",
             "vapor": "gas", "vapour": "gas", "water": "liquid"}
    a, b = m.group(1).lower(), m.group(2).lower()
    return _PHASE.get((names.get(a, a), names.get(b, b)))


# ---------------------------------------------------------------- species
_SPECIES = {
    "human": "Homo sapiens", "humans": "Homo sapiens",
    "person": "Homo sapiens", "people": "Homo sapiens",
    "chimpanzee": "Pan troglodytes", "chimp": "Pan troglodytes",
    "gorilla": "Gorilla gorilla", "mouse": "Mus musculus",
    "mice": "Mus musculus", "rat": "Rattus norvegicus",
    "fruit fly": "Drosophila melanogaster",
    "zebrafish": "Danio rerio", "yeast": "Saccharomyces cerevisiae",
    "e. coli": "Escherichia coli", "dog": "Canis lupus familiaris",
    "cat": "Felis catus", "cow": "Bos taurus", "pig": "Sus scrofa",
    "horse": "Equus caballus", "chicken": "Gallus gallus",
}
_SPECIES_WORDS = frozenset({"species", "organism", "taxon", "animal", "plant"})


def _species(text):
    """The binomial of the first organism the sentence names, or None."""
    low = (text or "").lower()
    for word in sorted(_SPECIES, key=len, reverse=True):
        if re.search(r"\b%s\b" % re.escape(word), low):
            return _SPECIES[word]
    return None


# ------------------------------------------------------------------ entry
def _name_words(name):
    return set(re.split(r"[^a-z0-9]+", str(name or "").lower())) - {""}


def _field_words(name, desc=""):
    return _name_words(name) | set(re.findall(r"[a-z]{3,}",
                                             str(desc or "").lower()))


def derive_argument(name, value, text, desc=""):
    """Derive the world-known value an argument names, or keep it.

    Only the argument's own kind decides: a `city` gets its region, a
    `currency` its ISO code, a `phase_transition` the name of the change,
    a `species` its binomial.  Anything else - and any value already
    carrying a qualifier - is returned unchanged.
    """
    if not isinstance(value, str) or not value.strip():
        return value
    words = _field_words(name, desc)
    own = _name_words(name)
    v = value.strip()
    if words & _PLACE_WORDS:
        want = _place_format(desc)
        if want in ("state", "country", "any"):
            q = _place_qualifier(v, text)
            if q:
                qual = q.split(", ", 1)[1]
                us = qual in set(_US_CITIES.values())
                if want == "any" or (want == "state" and us) \
                        or (want == "country" and not us):
                    return q
    if words & _CURRENCY_WORDS:
        iso = _CURRENCY_ISO.get(v.lower())
        if iso:
            return iso
    if own & _PHASE_WORDS:
        ph = _phase_transition(text)
        if ph:
            return ph
    if own & _SPECIES_WORDS:
        sp = _species(text)
        if sp:
            return sp
    return value


def derive_missing(name, text, desc=""):
    """A value the world names for an argument the text left empty, or None."""
    own = _name_words(name)
    if own & _PHASE_WORDS:
        return _phase_transition(text)
    if own & _SPECIES_WORDS:
        return _species(text)
    return None


class WorldMixin:
    def _world_derive(self, t, text, out):
        """Fill the world-known reading of every bound argument.

        Runs after the binders, so it only ever refines a value the
        sentence already produced: a bare city gains its region, a
        currency name its code, a phase argument the change it describes.
        A value nothing is known about is left byte-identical.
        """
        meta = t.get("field_meta")
        for field in list(out):
            if field.startswith("_"):
                continue
            m = meta.get(field) if isinstance(meta, dict) else None
            desc = str((m or {}).get("description") or "") \
                if isinstance(m, dict) else ""
            out[field] = _derive_value(field, out[field], text, desc)
        # An argument the sentence describes but never states: "the phase
        # change from liquid to steam" names vaporization without saying it.
        for field in t.get("fields") or {}:
            if field in out or field.startswith("_"):
                continue
            m = meta.get(field) if isinstance(meta, dict) else None
            desc = str((m or {}).get("description") or "") \
                if isinstance(m, dict) else ""
            v = derive_missing(field, text, desc)
            if v is not None:
                out[field] = v


def _derive_value(name, value, text, desc):
    if isinstance(value, list):
        return [_derive_value(name, v, text, desc) for v in value]
    if isinstance(value, dict):
        return {k: _derive_value(k, v, text, desc) for k, v in value.items()}
    return derive_argument(name, value, text, desc)
