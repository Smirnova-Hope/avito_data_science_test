import re


NUM_PATTERN = r"\d+(?:(?:[ \xa0]\d{3})+|[.,]\d{3}(?:[.,]\d{3})*|[.,]\d+)?"


NO_LETTER_AFTER = r"(?![а-яА-ЯёЁa-zA-Z])"

UNIT_MAG = (
    r"(?:"
    rf"т\.?[ \xa0]*р\.?{NO_LETTER_AFTER}"
    rf"|тысяч[иуа]?{NO_LETTER_AFTER}"
    rf"|тыс(?:яч|ч|щ)?\.?{NO_LETTER_AFTER}"
    rf"|тыщ\.?{NO_LETTER_AFTER}"
    rf"|миллион(?:ов|а|ы)?{NO_LETTER_AFTER}"
    rf"|мил(?:л|ь)?\.?{NO_LETTER_AFTER}"
    rf"|млн\.?{NO_LETTER_AFTER}"
    rf"|мл\.?{NO_LETTER_AFTER}"
    rf"|лям(?:ов|а|ы)?{NO_LETTER_AFTER}"
    rf"|кк{NO_LETTER_AFTER}"
    rf"|к{NO_LETTER_AFTER}"
    rf"|т\.?{NO_LETTER_AFTER}"
    rf"|м{NO_LETTER_AFTER}"
    r")"
)


UNIT_CUR = (
    r"(?:"
    rf"рублей{NO_LETTER_AFTER}"
    rf"|рубл(?:я|ь|ей)?{NO_LETTER_AFTER}"
    rf"|руб\.?{NO_LETTER_AFTER}"
    r"|₽|\$|€"
    rf"|р\.?{NO_LETTER_AFTER}"
    rf"|рэ\.?{NO_LETTER_AFTER}"
    r")"
)


PRICE_RE = re.compile(
    rf"(?<!\d)"
    rf"({NUM_PATTERN}"
    rf"(?:[ \xa0]*{UNIT_MAG}(?:[ \xa0]+\d{{1,3}}(?:[ \xa0]*{UNIT_MAG})?)?(?:[ \xa0]*{UNIT_CUR})?|[ \xa0]*{UNIT_CUR})?)",
    re.IGNORECASE,
)


WORD_PRICE_RE = re.compile(
    r"(?<!\w)("
    r"(?:(?:один|одного|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|полтора|пятьсот|триста|двести|четыреста|шестьсот|семьсот|восемьсот|девятьсот|пятьдесят|сорок|тридцать|двадцать)\s+)?"
    r"(?:миллион(?:а|ов)?|мильон(?:а|ов)?|лям(?:а|ов)?|лимон(?:а|ов)?|тысяч(?:а|у|и)?|сотку|сотка|полтинник|десятку|полмиллиона|полтора)"
    r"(?:\s+(?:\d{1,3}|тысяч(?:а|у|и)?|рублей|руб|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|пятьдесят|тридцать|двадцать))*"
    r")(?!\w)",
    re.IGNORECASE,
)


def extract_candidates(text):
    clean = re.sub(r"<[^>]+>", lambda m: " " * len(m.group(0)), text)
    candidates = []
    seen = set()

    for m in PRICE_RE.finditer(clean):
        span = m.group(1).strip()
        start, end = m.start(1), m.end(1)

        if span.endswith(".") and not re.search(r"т\.?\s*р\.$", span, re.IGNORECASE):
            span_clean = span.rstrip(".")
            if span_clean:
                end -= len(span) - len(span_clean)
                span = span_clean

        key = (start, end, span)
        if key not in seen and span:
            seen.add(key)
            candidates.append((span, start, end))

    for m in WORD_PRICE_RE.finditer(clean):
        span = m.group(1).strip()
        if span:
            key = (m.start(1), m.end(1), span)
            if key not in seen:
                seen.add(key)
                candidates.append((span, m.start(1), m.end(1)))

    return candidates


def parse_price_value(span):
    s = span.lower().replace("\xa0", " ").strip()
    mult = 1.0

    if re.search(r"(миллион|мильон|мил|млн|мл|лям|лимон|кк|(?:\d|\s)м\b)", s):
        mult = 1_000_000.0
    elif re.search(r"(тыс|тыщ|т\.?\s*р|(?:\d|\s)[кт]\.?\b)", s):
        mult = 1_000.0
    elif "полмиллиона" in s:
        return 500_000.0
    elif "сотку" in s or "сотка" in s:
        return 100_000.0
    elif "полтинник" in s:
        return 50_000.0

    m = re.search(r"\d+(?:[ ]\d{3})*(?:[.,]\d+)?", s)
    if m:
        num_str = m.group(0).replace(" ", "")
        if re.fullmatch(r"\d+(?:[.,]\d{3})+", num_str):
            val = float(re.sub(r"[.,]", "", num_str))
        else:
            val = float(num_str.replace(",", "."))
        return val * mult

    if "полтора" in s:
        return 1.5 * (mult if mult > 1 else 1_000_000.0)
    if mult > 1:
        return mult
    return 0.0
