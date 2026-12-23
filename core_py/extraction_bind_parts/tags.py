"""Field semantics: tags, accepted span kinds and their priority."""
import re


# ---------------------------------------------------------------------------
# field semantics -> accepted span kinds (priority order)
# ---------------------------------------------------------------------------

_TAGS = {
    "temporal": ("time", "date", "day", "timerange", "hour", "minute",
                 "month", "duration", "when", "start", "end", "since"),
    "party": ("party", "guest", "people", "person", "persons", "diners",
              "size", "group"),
    "rating": ("rating", "score", "star", "grade", "rank"),
    "place": ("city", "country", "state", "province", "region", "address",
              "location", "place", "poi", "landmark", "park", "origin",
              "destination", "geographic", "venue"),
    "person": ("person", "artist", "author", "singer", "band",
               "who", "performer", "actor", "director"),
    "owner": ("owner", "possessive"),
    "title": ("title", "name", "track", "album", "movie", "playlist",
              "entity", "object", "work", "book", "show", "song"),
    "type": ("type", "kind", "category", "genre", "cuisine", "dish",
             "medium", "select"),
    "service": ("service", "platform", "provider", "app", "source"),
    "sort": ("sort", "order", "rank", "quality"),
    "spatial": ("spatial", "relation", "distance", "near", "proximity"),
    "condition": ("condition", "weather", "forecast"),
    "temperature": ("temperature", "temp"),
    "money": ("price", "cost", "amount", "budget", "fee", "total", "money",
              "payment", "salary", "spent"),
    "unit": ("unit",),
    "year": ("year",),
    "series": ("series", "part"),
    "bool": ("required", "enabled", "flag"),
}


def _field_tags(field, base, anchor, meta):
    """Semantic tags of one field, from its name first, anchor/description next."""
    name = field.lower()
    ntok = set(re.findall(r"[a-z]+", name.replace("_", " ")))
    atok = set(re.findall(r"[a-z]+", anchor.replace("_", " ")))
    tags = set()
    # a type/select slot holds a category, never a proper name: "object_type"
    # is "TV show", not the title "TV"
    type_shape = bool(ntok & {"type", "select", "kind", "category", "genre"})
    if ntok & set(_TAGS["party"]):
        tags.add("party")
    if ntok & set(_TAGS["rating"]):
        tags.add("rating")
    if "rating" in tags and ntok & {"best", "max", "maximum", "scale",
                                     "denominator"}:
        # best_rating is the scale a score is out of ("four out of 6"),
        # not another reading of the score itself.
        tags.add("rating_den")
    if ntok & set(_TAGS["temporal"]) or (atok & set(_TAGS["temporal"])
                                        and not ntok & set(_TAGS["party"])):
        tags.add("temporal")
    if ntok & set(_TAGS["place"]) or atok & set(_TAGS["place"]):
        tags.add("place")
    if ntok & set(_TAGS["person"]):
        tags.add("person")
    if ntok & set(_TAGS["owner"]):
        tags.add("owner")
    if not type_shape and (ntok & set(_TAGS["title"])
                           or anchor.lower() in _TAGS["title"]):
        tags.add("title")
    if ntok & set(_TAGS["type"]):
        tags.add("type")
    if ntok & {"item", "music", "media", "track", "song", "movie", "show",
               "book", "series", "saga", "video", "podcast", "episode",
               "station", "playlist"}:
        tags.add("media")
    if "select" in ntok:
        tags.add("select")
    if ntok & {"cuisine", "dish", "food", "diet", "served"}:
        tags.add("cuisine")
    if ntok & {"facility", "amenity", "feature"}:
        tags.add("facility")
    if ntok & {"restaurant", "venue", "bar", "hotel", "cinema", "theater",
               "theatre"}:
        tags.add("venue")
    if ntok & set(_TAGS["service"]):
        tags.add("service")
    if ntok & set(_TAGS["sort"]):
        tags.add("sort")
    if ntok & set(_TAGS["spatial"]):
        tags.add("spatial")
    if ntok & set(_TAGS["condition"]):
        tags.add("condition")
    if ntok & set(_TAGS["temperature"]):
        tags.add("temperature")
    if ntok & set(_TAGS["money"]) or base == "money":
        tags.add("money")
    if ntok & set(_TAGS["unit"]):
        tags.add("unit")
    if ntok & set(_TAGS["year"]) or anchor == "year":
        tags.add("year")
    if ntok & set(_TAGS["series"]):
        tags.add("series")
    if ntok & {"topic", "subject", "theme", "hobby", "activity",
               "interest"}:
        tags.add("topic")
    if ntok & set(_TAGS["bool"]) or base == "boolean":
        tags.add("bool")
    if base == "number" and not tags:
        tags.add("number")
    return tags


_ACCEPT = {
    "owner": ("owner",),
    "select": ("select",),
    "temporal": ("temporal", "month", "date"),
    "party": ("party_desc", "party_num", "number"),
    "rating": ("rating_num", "rating_den", "unit"),
    "rating_den": ("rating_den", "rating_num", "unit"),
    "place": ("place", "place_city", "place_state", "address"),
    "person": ("artist", "title"),
    "title": ("title", "type", "playlist"),
    "media": ("type",),
    "type": ("type", "venue", "series", "select", "format"),
    "cuisine": ("cuisine", "venue", "type"),
    "facility": ("cuisine", "venue", "type"),
    "venue": ("venue", "type", "cuisine"),
    "service": ("service", "artist"),
    "sort": ("sort",),
    "spatial": ("spatial",),
    "condition": ("condition",),
    "temperature": ("temperature", "condition"),
    "money": ("money", "number"),
    "unit": ("unit",),
    "year": ("year", "number"),
    "series": ("series", "type"),
    "topic": ("topic", "hobby"),
    "bool": ("bool",),
    "number": ("number", "party_num", "rating_num", "year"),
}


def _accept_kinds(tags):
    out = []
    for tag in ("owner", "select", "party", "rating_den", "rating",
                "temporal", "place", "person", "title", "media",
                "venue", "type", "cuisine", "facility", "service", "sort",
                "spatial", "condition", "topic",
                "temperature", "money", "unit", "year", "series", "bool",
                "number"):
        if tag in tags:
            for k in _ACCEPT[tag]:
                if k not in out:
                    out.append(k)
    return out
