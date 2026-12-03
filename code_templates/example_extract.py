"""
code_templates/example_extract.py - builder for the EXAMPLE task
tasks/example_extract.json (personal details in Romanian messages).

It shows the pattern for any builder:
  1. invent the answer first (random values, some fields left out),
  2. write the text from that answer with varied templates,
  3. return (text, answer). The answer is correct because the text was made from it.

Variety comes from: which fields appear, name order and case, 7 date
formats, 4 phone formats, 4 writing styles, scenarios, greetings, text with
and without diacritics, and small typos in the filler words. The values
themselves never get typos, so the answer always matches the text.

All names and numbers are invented. No real people.
"""
from __future__ import annotations

import random
import unicodedata

LAST_NAMES = [
    "Popescu", "Ionescu", "Popa", "Pop", "Radu", "Dumitrescu", "Stan", "Stoica", "Gheorghe", "Matei",
    "Ciobanu", "Rusu", "Munteanu", "Constantin", "Mihai", "Lungu", "Nistor", "Florea", "Toma", "Șerban",
    "Moldovan", "Kovács", "Szabó", "Tănase", "Bălan", "Dobre", "Ene", "Marinescu", "Crăciun", "Neagu",
]
FIRST_NAMES_M = ["Ion", "Andrei", "Mihai", "Alexandru", "Ștefan", "Bogdan", "Vlad", "Răzvan", "Cristian",
                 "Gabriel", "Florin", "Dan", "Tudor", "Lucian", "István", "Andrei Mihai", "Ioan"]
FIRST_NAMES_F = ["Maria", "Elena", "Ana", "Ioana", "Andreea", "Alexandra", "Cristina", "Mihaela",
                 "Raluca", "Ștefania", "Diana", "Irina", "Larisa", "Éva", "Ana Maria", "Ioana Elena"]
CITIES = ["Cluj-Napoca", "București", "Timișoara", "Iași", "Brașov", "Constanța", "Oradea", "Sibiu",
          "Arad", "Baia Mare", "Târgu Mureș", "Satu Mare", "Bistrița", "Alba Iulia", "Turda", "Dej",
          "Zalău", "Suceava", "Pitești", "Craiova"]
MONTHS = ["ianuarie", "februarie", "martie", "aprilie", "mai", "iunie", "iulie", "august",
          "septembrie", "octombrie", "noiembrie", "decembrie"]
MONTHS_SHORT = ["ian", "feb", "mar", "apr", "mai", "iun", "iul", "aug", "sept", "oct", "nov", "dec"]
DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

SCENARIOS = [
    "Aș dori o programare pentru buletin.",
    "Vreau să îmi schimb domiciliul.",
    "Am nevoie de un certificat fiscal.",
    "Doresc o programare la primărie.",
    "Vreau să depun cererea pentru permisul de parcare.",
    "Am o greșeală în act și vreau să o corectez.",
    "Îmi expiră buletinul luna viitoare.",
]
GREETINGS = ["Bună ziua,", "Bună,", "Salut,", "Stimată doamnă / Stimate domn,", "Hello,", ""]
CLOSINGS = ["Mulțumesc!", "Vă mulțumesc anticipat.", "Aștept un răspuns.", "Mersi", "Cu stimă.", ""]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def strip_diacritics(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return unicodedata.normalize("NFC", "".join(c for c in text if not unicodedata.combining(c)))


def add_typo(word: str, rng: random.Random) -> str:
    """Swap two neighbouring letters, like a quick typist."""
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def typo_text(text: str, rng: random.Random, chance: float) -> str:
    return " ".join(add_typo(w, rng) if rng.random() < chance else w for w in text.split(" "))


def random_date(rng: random.Random) -> tuple[int, int, int]:
    year = rng.randint(1945, 2007)
    month = rng.randint(1, 12)
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    last_day = 29 if month == 2 and leap else DAYS_IN_MONTH[month - 1]
    return year, month, rng.randint(1, last_day)


def write_date(year: int, month: int, day: int, rng: random.Random) -> str:
    """The same date written the many ways people write dates."""
    return rng.choice([
        f"{day:02d}.{month:02d}.{year}",
        f"{day}.{month}.{year}",
        f"{day:02d}/{month:02d}/{year}",
        f"{day:02d}-{month:02d}-{year}",
        f"{day} {MONTHS[month - 1]} {year}",
        f"{day} {MONTHS_SHORT[month - 1]} {year}",
        f"{year}-{month:02d}-{day:02d}",
    ])


def random_phone(rng: random.Random) -> str:
    digits = "07" + "".join(str(rng.randint(0, 9)) for _ in range(8))
    return rng.choice([
        digits,
        f"{digits[:4]} {digits[4:7]} {digits[7:]}",
        f"{digits[:4]}-{digits[4:7]}-{digits[7:]}",
        f"+40 {digits[1:4]} {digits[4:7]} {digits[7:]}",
    ])


# --------------------------------------------------------------------------
# The builder
# --------------------------------------------------------------------------
def make_example(rng: random.Random) -> tuple[str, dict]:
    # 1. Invent the answer. Each field appears with some probability; at least one appears.
    female = rng.random() < 0.5
    has = {
        "name": rng.random() < 0.85,
        "birthDate": rng.random() < 0.6,
        "city": rng.random() < 0.6,
        "phone": rng.random() < 0.5,
    }
    if not any(has.values()):
        has[rng.choice(list(has))] = True

    last = rng.choice(LAST_NAMES)
    first = rng.choice(FIRST_NAMES_F if female else FIRST_NAMES_M)
    if rng.random() < 0.2:
        last = last.upper()  # forms often have the family name in capitals
    city = rng.choice(CITIES)
    phone = random_phone(rng)
    year, month, day = random_date(rng)
    date_text = write_date(year, month, day, rng)

    # Some people write without diacritics. Values must then match the text exactly.
    no_diacritics = rng.random() < 0.4
    if no_diacritics:
        last, first, city = strip_diacritics(last), strip_diacritics(first), strip_diacritics(city)

    # 2. Write the text from the answer.
    born = "născută" if female else "născut"
    name_text = rng.choice([f"{last} {first}", f"{first} {last}"])
    style = rng.choice(["sentence", "list", "chat", "formal"])
    filler_typos = 0.08 if rng.random() < 0.3 else 0.0

    if style == "list":
        lines = []
        if has["name"]:
            lines += [f"- nume: {last}", f"- prenume: {first}"] if rng.random() < 0.6 else [f"- nume: {name_text}"]
        if has["birthDate"]:
            lines.append(f"- data nașterii: {date_text}")
        if has["city"]:
            lines.append(f"- localitate: {city}")
        if has["phone"]:
            lines.append(f"- telefon: {phone}")
        rng.shuffle(lines)
        head = typo_text(rng.choice(SCENARIOS), rng, filler_typos)
        text = head + "\n" + "\n".join(lines)

    elif style == "formal":
        parts = []
        subject = "Subsemnata" if female else "Subsemnatul"
        parts.append(f"{subject} {name_text}" if has["name"] else subject)
        if has["birthDate"]:
            parts.append(f"{born} la data de {date_text}")
        if has["city"]:
            parts.append(f"cu domiciliul în {city}")
        if has["phone"]:
            parts.append(f"telefon {phone}")
        request = rng.choice(SCENARIOS).rstrip(".").lower()
        text = ", ".join(parts) + f", vă rog să mă ajutați: {request}."

    else:  # sentence or chat
        pieces = []
        if has["name"]:
            pieces.append(rng.choice([f"mă numesc {name_text}", f"sunt {name_text}", f"numele meu este {name_text}"]))
        extra = []
        if has["birthDate"]:
            extra.append(rng.choice([f"{born} pe {date_text}", f"data nașterii {date_text}"]))
        if has["city"]:
            extra.append(rng.choice([f"din {city}", f"locuiesc în {city}", f"domiciliul în {city}"]))
        if has["phone"]:
            extra.append(rng.choice([f"tel {phone}", f"mă puteți suna la {phone}", f"nr. de telefon {phone}"]))
        rng.shuffle(extra)
        pieces += extra
        body = ", ".join(pieces)
        greeting = typo_text(rng.choice(GREETINGS), rng, filler_typos)
        scenario = typo_text(rng.choice(SCENARIOS), rng, filler_typos)
        closing = typo_text(rng.choice(CLOSINGS), rng, filler_typos)
        if style == "chat":
            text = f"{greeting.lower()} {body}. {scenario.lower()}".strip()
        else:
            ordered = [greeting, f"{body[:1].upper()}{body[1:]}.", scenario, closing]
            if rng.random() < 0.5:
                ordered[1], ordered[2] = ordered[2], ordered[1]
            text = " ".join(p for p in ordered if p)

    if no_diacritics:
        text = strip_diacritics(text)

    # 3. The answer, computed from what was written.
    output = {
        "lastName": last if has["name"] else None,
        "firstName": first if has["name"] else None,
        "birthDate": f"{year:04d}-{month:02d}-{day:02d}" if has["birthDate"] else None,
        "city": city if has["city"] else None,
        "phone": phone if has["phone"] else None,
    }
    return text, output


if __name__ == "__main__":
    # Quick look: python code_templates/example_extract.py
    import json

    demo_rng = random.Random(7)
    for _ in range(5):
        sample_text, sample_output = make_example(demo_rng)
        print(sample_text)
        print("  ->", json.dumps(sample_output, ensure_ascii=False))
        print()
