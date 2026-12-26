"""Type-slot gate for hop answers (Round 10 P0).

Deterministic organ: maps a hop subquestion to the coarse type of the
expected answer (country / place / person / org / name) and vetoes a
candidate answer of the wrong coarse type, so a nationality adjective
("british" in a birthplace slot), a person in a "come from" slot, or a
bare party adjective does not get substituted into the final question.

No model is trained here; the gazetteer and adjective lists are public
knowledge (country names, demonyms, common party adjectives).
"""
import re
from typing import Optional

# Sovereign countries and common historical/alias forms (lowercase).
_COUNTRY_NAMES = {
    "afghanistan", "albania", "algeria", "andorra", "angola",
    "antigua and barbuda", "argentina", "armenia", "australia", "austria",
    "azerbaijan", "bahamas", "bahrain", "bangladesh", "barbados", "belarus",
    "belgium", "belize", "benin", "bhutan", "bolivia", "bosnia and herzegovina",
    "botswana", "brazil", "brunei", "bulgaria", "burkina faso", "burundi",
    "cambodia", "cameroon", "canada", "cape verde", "central african republic",
    "chad", "chile", "china", "colombia", "comoros", "congo", "costa rica",
    "croatia", "cuba", "cyprus", "czech republic", "czechia", "denmark",
    "djibouti", "dominica", "dominican republic", "ecuador", "egypt",
    "el salvador", "equatorial guinea", "eritrea", "estonia", "eswatini",
    "ethiopia", "fiji", "finland", "france", "gabon", "gambia", "georgia",
    "germany", "ghana", "greece", "grenada", "guatemala", "guinea",
    "guinea-bissau", "guyana", "haiti", "honduras", "hungary", "iceland",
    "india", "indonesia", "iran", "iraq", "ireland", "israel", "italy",
    "ivory coast", "cote d'ivoire", "jamaica", "japan", "jordan", "kazakhstan",
    "kenya", "kiribati", "kuwait", "kyrgyzstan", "laos", "latvia", "lebanon",
    "lesotho", "liberia", "libya", "liechtenstein", "lithuania", "luxembourg",
    "madagascar", "malawi", "malaysia", "maldives", "mali", "malta",
    "marshall islands", "mauritania", "mauritius", "mexico", "micronesia",
    "moldova", "monaco", "mongolia", "montenegro", "morocco", "mozambique",
    "myanmar", "burma", "namibia", "nauru", "nepal", "netherlands",
    "new zealand", "nicaragua", "niger", "nigeria", "north korea",
    "north macedonia", "norway", "oman", "pakistan", "palau", "palestine",
    "panama", "papua new guinea", "paraguay", "peru", "philippines", "poland",
    "portugal", "qatar", "romania", "russia", "rwanda", "saint kitts and nevis",
    "saint lucia", "saint vincent and the grenadines", "samoa", "san marino",
    "sao tome and principe", "saudi arabia", "senegal", "serbia", "seychelles",
    "sierra leone", "singapore", "slovakia", "slovenia", "solomon islands",
    "somalia", "south africa", "south korea", "south sudan", "spain",
    "sri lanka", "sudan", "suriname", "sweden", "switzerland", "syria",
    "taiwan", "tajikistan", "tanzania", "thailand", "timor-leste", "togo",
    "tonga", "trinidad and tobago", "tunisia", "turkey", "turkmenistan",
    "tuvalu", "uganda", "ukraine", "united arab emirates",
    "united kingdom", "united states", "uruguay", "uzbekistan", "vanuatu",
    "vatican city", "venezuela", "vietnam", "yemen", "zambia", "zimbabwe",
    # common short forms / historical states that appear as answers
    "u.s.", "u.s", "us", "usa", "u.s.a.", "united states of america",
    "uk", "u.k.", "great britain", "britain", "england", "scotland",
    "wales", "northern ireland", "ussr", "soviet union", "czechoslovakia",
    "yugoslavia", "east germany", "west germany", "rhodesia", "zaire",
    "congo-brazzaville", "congo-kinshasa", "hong kong", "macau", "korea",
}

# Nationality / demonym / ideology adjectives that are never a valid answer
# for a place / country / person / org slot.
_ADJECTIVES = {
    "british", "brazilian", "american", "chinese", "french", "german",
    "indian", "italian", "japanese", "spanish", "russian", "canadian",
    "australian", "mexican", "dutch", "swedish", "norwegian", "polish",
    "turkish", "korean", "vietnamese", "indonesian", "thai", "nigerian",
    "kenyan", "egyptian", "iranian", "iraqi", "israeli", "saudi",
    "argentine", "argentinian", "portuguese", "greek", "belgian", "swiss",
    "austrian", "czech", "hungarian", "romanian", "ukrainian", "filipino",
    "malaysian", "singaporean", "pakistani", "bangladeshi", "nepali",
    "moroccan", "algerian", "tunisian", "ethiopian", "ghanaian", "scottish",
    "welsh", "irish", "english", "danish", "finnish", "icelandic", "croatian",
    "serbian", "bulgarian", "slovak", "slovenian", "estonian", "latvian",
    "lithuanian", "colombian", "peruvian", "chilean", "venezuelan", "cuban",
    "dominican", "haitian", "jamaican", "trinidadian", "bahamian",
    "panamanian", "costa rican", "guatemalan", "honduran", "salvadoran",
    "nicaraguan", "paraguayan", "uruguayan", "bolivian", "ecuadorian",
    "puerto rican", "democratic", "republican", "socialist", "liberal",
    "conservative",
}

_NAV_RE = re.compile(
    r"(?i)(?:-\s*wikipedia\b|\bwikipedia\b|\bbaiduwiki\b|\breposted\b|"
    r"\bwiki\s*$|\bexternal links\b|\bsee also\b)")
_JUNK_TOKENS = {
    "search", "search results", "schedule", "time", "home", "menu", "login",
    "wikipedia", "wiki", "reposted", "baiduwiki", "navigation", "contents",
    "references", "overview",
}
_HINTS = {
    "country": "country name",
    "place": "place name",
    "person": "person name",
    "org": "organization name",
    "name": "name",
}


def slot_type(subquestion: str, kind: str = "", noun: str = "") -> str:
    """Coarse expected answer type for a hop subquestion."""
    q = " " + " ".join((subquestion or "").lower().split()) + " "
    if re.search(r"\b(political party|which party|what party|party)\b", q):
        return "org"
    if re.search(
            r"\b(which country|what country|country of|which nation|"
            r"what nation|come from|comes from|came from|from which|"
            r"where (?:did|does|is|was|do) .+? from)\b", q):
        return "country"
    if re.search(
            r"\b(which city|what city|which town|what town|birthplace|"
            r"where (?:was|were) .+? born|where is|where was|where did|"
            r"capital of|located)\b", q):
        return "place"
    if re.search(r"\b(who|whom|whose)\b", q):
        return "person"
    if kind in ("country", "place", "person", "org"):
        return "country" if kind == "place" and "country" in q else kind
    return "name"


def hint(slot: str) -> str:
    return _HINTS.get(slot, "name")


def veto(answer: str, slot: str, subquestion: str = "") -> bool:
    """True when the candidate clearly has the wrong coarse type."""
    text = " ".join(str(answer or "").split())
    if not text:
        return False
    low = text.lower().strip(" .,;:'\"")
    if not low:
        return False
    if _NAV_RE.search(text) or low in _JUNK_TOKENS:
        return True
    if text.count(",") >= 2:
        return True
    if low in _ADJECTIVES:
        return True
    if slot == "country":
        return low not in _COUNTRY_NAMES
    if slot == "person":
        if low in _COUNTRY_NAMES:
            return True
        if " and " in low or len(text.split()) > 5:
            return True
        return False
    if slot == "place":
        return len(text.split()) > 6
    if slot == "org":
        if low in _COUNTRY_NAMES:
            return True
        if re.search(r"\bparty\b", (subquestion or "").lower()) \
                and "party" not in low:
            return True
        return False
    return False


__all__ = ["slot_type", "veto", "hint"]
