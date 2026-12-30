"""Hindi, English, and Hinglish text detection, normalization, and sentence chunking.

Open-weight Hindi/multilingual TTS models frequently mispronounce raw digits,
Indian currency (₹1,49,500), OTPs, dates, and very long paragraphs. This module
normalizes those patterns into natural spoken Hindi or English words and splits
long scripts cleanly at sentence boundaries (including Devanagari purna viram `।`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
DEVANAGARI_RANGE = re.compile(r"[\u0900-\u097F]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]+")

# Exact Hindi cardinal words for 0..99 (Hindi numbers under 100 are irregular).
HINDI_0_TO_99 = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानबे", "बानबे", "तिरानबे", "चौरानबे", "पचानबे", "छियानबे", "सत्तानबे", "अट्ठानबे", "निन्यानबे",
]

ENGLISH_0_TO_19 = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
]
ENGLISH_TENS = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
]

HINDI_MONTHS = {
    1: "जनवरी", 2: "फ़रवरी", 3: "मार्च", 4: "अप्रैल", 5: "मई", 6: "जून",
    7: "जुलाई", 8: "अगस्त", 9: "सितंबर", 10: "अक्टूबर", 11: "नवंबर", 12: "दिसंबर",
}
ENGLISH_MONTHS = {
    1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December",
}

# Common Romanized Hindi tokens to help distinguish Hinglish from pure English.
ROMAN_HINDI_MARKERS = {
    "aap", "aapka", "aapki", "aaj", "abhi", "achha", "accha", "aur", "bahut",
    "bhi", "bhai", "chalo", "dekho", "dost", "hai", "hain", "ham", "hum", "hoon",
    "hun", "kaise", "kaisa", "kal", "karna", "karo", "kya", "kyun", "kyunki",
    "lekin", "main", "mera", "meri", "mere", "mujhe", "nahi", "nahin", "namaste",
    "par", "phir", "raha", "rahi", "rahe", "sab", "sahi", "samajh", "sirf",
    "theek", "thik", "toh", "tum", "tumhara", "wala", "wali", "yaar", "yahan",
    "yeh", "woh", "zaroor",
}

ENGLISH_ABBREVIATIONS = {
    r"\bDr\.": "Doctor",
    r"\bMr\.": "Mister",
    r"\bMrs\.": "Missus",
    r"\bMs\.": "Miss",
    r"\bProf\.": "Professor",
    r"\bSt\.": "Saint",
    r"\bvs\.": "versus",
    r"\be\.g\.": "for example",
    r"\bi\.e\.": "that is",
    r"\betc\.": "et cetera",
}


@dataclass
class NormalizationResult:
    """Output of text normalization and chunking."""

    original_text: str
    normalized_text: str
    detected_language: str  # hi | en | hinglish
    target_language: str  # hi | en | hinglish
    chunks: list[str]


def detect_language(text: str) -> str:
    """Detect whether text is primarily Hindi (Devanagari), English, or Hinglish."""
    deva_chars = len(DEVANAGARI_RANGE.findall(text))
    latin_words = [w.lower() for w in LATIN_WORD_RE.findall(text)]
    latin_chars = sum(len(w) for w in latin_words)

    if deva_chars > 0 and latin_chars == 0:
        return "hi"
    if deva_chars > 0 and latin_chars > 0:
        # Mixed Devanagari + English words
        latin_ratio = latin_chars / max(1, deva_chars + latin_chars)
        return "hinglish" if latin_ratio >= 0.15 else "hi"

    if latin_words:
        hits = sum(1 for w in latin_words if w in ROMAN_HINDI_MARKERS)
        if hits >= 2 or (hits >= 1 and len(latin_words) <= 4):
            return "hinglish"
    return "en"


def int_to_hindi_words(n: int) -> str:
    """Convert a non-negative integer into Indian-system spoken Hindi words."""
    if n < 0:
        return f"माइनस {int_to_hindi_words(-n)}"
    if n < 100:
        return HINDI_0_TO_99[n]

    parts: list[str] = []
    if n >= 10_000_000:
        crore, n = divmod(n, 10_000_000)
        parts.append(f"{int_to_hindi_words(crore)} करोड़")
    if n >= 100_000:
        lakh, n = divmod(n, 100_000)
        parts.append(f"{int_to_hindi_words(lakh)} लाख")
    if n >= 1_000:
        thousand, n = divmod(n, 1_000)
        parts.append(f"{int_to_hindi_words(thousand)} हज़ार")
    if n >= 100:
        hundred, n = divmod(n, 100)
        parts.append(f"{HINDI_0_TO_99[hundred]} सौ")
    if n > 0:
        parts.append(HINDI_0_TO_99[n])
    return " ".join(parts)


def int_to_english_words(n: int, indian_system: bool = True) -> str:
    """Convert an integer to English words (Indian lakh/crore system by default)."""
    if n < 0:
        return f"minus {int_to_english_words(-n, indian_system=indian_system)}"
    if n < 20:
        return ENGLISH_0_TO_19[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return ENGLISH_TENS[tens] if rem == 0 else f"{ENGLISH_TENS[tens]} {ENGLISH_0_TO_19[rem]}"
    if n < 1_000:
        hundreds, rem = divmod(n, 100)
        head = f"{ENGLISH_0_TO_19[hundreds]} hundred"
        return head if rem == 0 else f"{head} {int_to_english_words(rem, indian_system=indian_system)}"

    parts: list[str] = []
    if indian_system:
        if n >= 10_000_000:
            crore, n = divmod(n, 10_000_000)
            parts.append(f"{int_to_english_words(crore, indian_system=True)} crore")
        if n >= 100_000:
            lakh, n = divmod(n, 100_000)
            parts.append(f"{int_to_english_words(lakh, indian_system=True)} lakh")
        if n >= 1_000:
            thousand, n = divmod(n, 1_000)
            parts.append(f"{int_to_english_words(thousand, indian_system=True)} thousand")
    else:
        for unit_val, unit_name in (
            (1_000_000_000, "billion"),
            (1_000_000, "million"),
            (1_000, "thousand"),
        ):
            if n >= unit_val:
                chunk, n = divmod(n, unit_val)
                parts.append(f"{int_to_english_words(chunk, indian_system=False)} {unit_name}")

    if n > 0:
        parts.append(int_to_english_words(n, indian_system=indian_system))
    return " ".join(parts)


def digits_to_spoken(digits: str, lang: str) -> str:
    """Spell out a digit string one digit at a time (ideal for OTPs and PINs)."""
    clean = digits.translate(DEVANAGARI_DIGITS)
    table = HINDI_0_TO_99 if lang == "hi" else ENGLISH_0_TO_19
    return " ".join(table[int(ch)] for ch in clean if ch.isdigit())


def _number_to_words(num_str: str, lang: str) -> str:
    cleaned = num_str.translate(DEVANAGARI_DIGITS).replace(",", "")
    if "." in cleaned:
        whole_s, frac_s = cleaned.split(".", 1)
        whole_words = (
            int_to_hindi_words(int(whole_s))
            if lang == "hi"
            else int_to_english_words(int(whole_s))
        )
        point_word = "दशमलव" if lang == "hi" else "point"
        frac_words = digits_to_spoken(frac_s, lang)
        return f"{whole_words} {point_word} {frac_words}".strip()
    val = int(cleaned)
    return int_to_hindi_words(val) if lang == "hi" else int_to_english_words(val)


def normalize_text(
    text: str,
    language: str = "auto",
    max_chunk_chars: int = 240,
) -> NormalizationResult:
    """Normalize Hindi, English, or Hinglish text for reliable TTS pronunciation."""
    original = text.strip()
    detected = detect_language(original)
    target = detected if language == "auto" else language.lower()
    # Number spelling uses Hindi words for pure Devanagari Hindi, English words for English/Hinglish
    # (unless Hinglish contains Devanagari script predominantly).
    if target == "hi":
        num_lang = "hi"
    elif target == "hinglish":
        deva_count = len(DEVANAGARI_RANGE.findall(original))
        latin_count = sum(len(w) for w in LATIN_WORD_RE.findall(original))
        num_lang = "hi" if deva_count > latin_count else "en"
    else:
        num_lang = "en"

    out = original.translate(DEVANAGARI_DIGITS)
    out = re.sub(r"\s+", " ", out).strip()

    # 1. OTP / PIN / Code digit-by-digit expansion (e.g., "OTP 482910" or "ओटीपी 482910")
    def _replace_otp(match: re.Match[str]) -> str:
        prefix = match.group(1)
        sep = match.group(2)
        digits = match.group(3)
        return f"{prefix}{sep}{digits_to_spoken(digits, num_lang)}"

    out = re.sub(
        r"\b(OTP|PIN|CVV|ओटीपी|पिन)([\s:\-]+)(\d{4,8})\b",
        _replace_otp,
        out,
        flags=re.IGNORECASE,
    )

    # 2. Indian currency: ₹1,49,500 / Rs. 500 / INR 250.50
    def _replace_currency(match: re.Match[str]) -> str:
        raw_num = match.group(2).replace(",", "")
        unit_hi = "रुपये"
        unit_en = "rupees"
        if "." in raw_num:
            rs_part, paise_part = raw_num.split(".", 1)
            paise_part = (paise_part + "0")[:2]
            rs_val = int(rs_part or "0")
            paise_val = int(paise_part or "0")
            if num_lang == "hi":
                if paise_val > 0:
                    return f"{int_to_hindi_words(rs_val)} {unit_hi} और {int_to_hindi_words(paise_val)} पैसे"
                return f"{int_to_hindi_words(rs_val)} {unit_hi}"
            if paise_val > 0:
                return f"{int_to_english_words(rs_val)} {unit_en} and {int_to_english_words(paise_val)} paise"
            return f"{int_to_english_words(rs_val)} {unit_en}"
        val = int(raw_num)
        if num_lang == "hi":
            return f"{int_to_hindi_words(val)} {unit_hi}"
        return f"{int_to_english_words(val)} {'rupee' if val == 1 else unit_en}"

    out = re.sub(
        r"(₹|Rs\.?|INR)\s*(\d[\d,]*(?:\.\d{1,2})?)",
        _replace_currency,
        out,
        flags=re.IGNORECASE,
    )

    # 3. USD currency: $100
    def _replace_usd(match: re.Match[str]) -> str:
        raw_num = match.group(1)
        words = _number_to_words(raw_num, num_lang)
        return f"{words} डॉलर" if num_lang == "hi" else f"{words} dollars"

    out = re.sub(r"\$\s*(\d[\d,]*(?:\.\d{1,2})?)", _replace_usd, out)

    # 4. Dates: DD/MM/YYYY or DD-MM-YYYY
    def _replace_date(match: re.Match[str]) -> str:
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return match.group(0)
        if num_lang == "hi":
            return f"{int_to_hindi_words(day)} {HINDI_MONTHS[month]} {int_to_hindi_words(year)}"
        return f"{int_to_english_words(day)} {ENGLISH_MONTHS[month]} {int_to_english_words(year)}"

    out = re.sub(r"\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\b", _replace_date, out)

    # 5. Times: 5:30 PM / 10:00 AM
    def _replace_time(match: re.Match[str]) -> str:
        hour = int(match.group(1))
        minute = int(match.group(2))
        meridiem = (match.group(3) or "").upper()
        if num_lang == "hi":
            h_w = int_to_hindi_words(hour)
            if minute == 0:
                base = f"{h_w} बजे"
            else:
                base = f"{h_w} बजकर {int_to_hindi_words(minute)} मिनट"
            if meridiem == "AM":
                return f"सुबह {base}"
            if meridiem == "PM":
                return f"शाम {base}" if hour < 8 else f"रात {base}"
            return base
        h_w = int_to_english_words(hour)
        m_w = "o'clock" if minute == 0 else (
            f"oh {int_to_english_words(minute)}" if minute < 10 else int_to_english_words(minute)
        )
        mer = f" {meridiem.replace('A', 'A ').replace('P', 'P ').strip()}" if meridiem else ""
        return f"{h_w} {m_w}{mer}".strip()

    out = re.sub(r"\b(\d{1,2}):(\d{2})\s*(AM|PM)?\b", _replace_time, out, flags=re.IGNORECASE)

    # 6. Percentages: 25% or 7.5%
    def _replace_percent(match: re.Match[str]) -> str:
        words = _number_to_words(match.group(1), num_lang)
        return f"{words} प्रतिशत" if num_lang == "hi" else f"{words} percent"

    out = re.sub(r"(\d[\d,]*(?:\.\d+)?)\s*%", _replace_percent, out)

    # 7. English abbreviations
    if num_lang == "en":
        for pat, repl in ENGLISH_ABBREVIATIONS.items():
            out = re.sub(pat, repl, out)

    # 8. Remaining standalone numbers (up to 9 digits -> full words; 10+ digits -> phone/ID digits)
    def _replace_number(match: re.Match[str]) -> str:
        raw = match.group(0)
        plain = raw.replace(",", "")
        if "." not in plain and len(plain) >= 10:
            return digits_to_spoken(plain, num_lang)
        try:
            return _number_to_words(raw, num_lang)
        except ValueError:
            return raw

    out = re.sub(r"\b\d[\d,]*(?:\.\d+)?\b", _replace_number, out)

    # Clean repeated whitespace
    out = re.sub(r"\s+", " ", out).strip()
    chunks = chunk_text(out, max_chars=max_chunk_chars)

    return NormalizationResult(
        original_text=original,
        normalized_text=out,
        detected_language=detected,
        target_language=target,
        chunks=chunks,
    )


def chunk_text(text: str, max_chars: int = 240) -> list[str]:
    """Split text cleanly along sentence boundaries (English & Hindi purna viram)."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    # Split after sentence-ending punctuation (., !, ?, ।, ॥) followed by whitespace
    sentences = re.split(r"(?<=[.!?।॥])\s+", cleaned)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        if len(sent) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Break long sentence on commas/semicolons first, then words
            clauses = re.split(r"(?<=[,;:])\s+", sent)
            buf = ""
            for clause in clauses:
                if len(clause) > max_chars:
                    if buf:
                        chunks.append(buf)
                        buf = ""
                    words = clause.split(" ")
                    wbuf = ""
                    for word in words:
                        candidate = f"{wbuf} {word}".strip() if wbuf else word
                        if len(candidate) <= max_chars:
                            wbuf = candidate
                        else:
                            if wbuf:
                                chunks.append(wbuf)
                            wbuf = word
                    if wbuf:
                        buf = wbuf
                else:
                    candidate = f"{buf} {clause}".strip() if buf else clause
                    if len(candidate) <= max_chars:
                        buf = candidate
                    else:
                        if buf:
                            chunks.append(buf)
                        buf = clause
            if buf:
                current = buf
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent

    if current:
        chunks.append(current)

    return chunks
