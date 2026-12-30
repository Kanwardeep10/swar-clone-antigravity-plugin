"""Tests for Hindi, English, and Hinglish text normalization and chunking."""

from __future__ import annotations

from swar_clone.text_normalizer import (
    chunk_text,
    detect_language,
    int_to_english_words,
    int_to_hindi_words,
    normalize_text,
)


def test_language_detection() -> None:
    assert detect_language("नमस्ते, आप कैसे हैं?") == "hi"
    assert detect_language("Hello, welcome to my channel!") == "en"
    assert detect_language("नमस्ते friends, आज हम Python coding सीखेंगे।") == "hinglish"
    assert detect_language("Yaar aaj ka plan bahut sahi hai") == "hinglish"


def test_hindi_number_words() -> None:
    assert int_to_hindi_words(0) == "शून्य"
    assert int_to_hindi_words(19) == "उन्नीस"
    assert int_to_hindi_words(47) == "सैंतालीस"
    assert int_to_hindi_words(99) == "निन्यानबे"
    assert int_to_hindi_words(149500) == "एक लाख उनचास हज़ार पाँच सौ"
    assert int_to_hindi_words(20000000) == "दो करोड़"


def test_english_indian_number_words() -> None:
    assert int_to_english_words(149500) == "one lakh forty nine thousand five hundred"
    assert int_to_english_words(10000000) == "one crore"


def test_hindi_currency_otp_date_and_devanagari_digits() -> None:
    res = normalize_text(
        "आपका ऑर्डर ₹1,499 का है और ओटीपी 482910 है। तारीख 15/08/2026 को शाम 5:30 बजे।",
        language="hi",
    )
    assert "एक हज़ार चार सौ निन्यानबे रुपये" in res.normalized_text
    assert "चार आठ दो नौ एक शून्य" in res.normalized_text
    assert "पंद्रह अगस्त दो हज़ार छब्बीस" in res.normalized_text
    assert "पाँच बजकर तीस मिनट" in res.normalized_text

    deva = normalize_text("कीमत ₹२५० और छूट १५% है।", language="hi")
    assert "दो सौ पचास रुपये" in deva.normalized_text
    assert "पंद्रह प्रतिशत" in deva.normalized_text


def test_english_currency_otp_and_abbreviations() -> None:
    res = normalize_text(
        "Dr. Sharma paid Rs. 2,500.50 on 15/08/2026 at 5:30 PM with OTP 908172 (18.5%).",
        language="en",
    )
    assert "Doctor Sharma" in res.normalized_text
    assert "two thousand five hundred rupees and fifty paise" in res.normalized_text
    assert "fifteen August two thousand twenty six" in res.normalized_text
    assert "nine zero eight one seven two" in res.normalized_text
    assert "eighteen point five percent" in res.normalized_text


def test_sentence_chunking_respects_hindi_purna_viram() -> None:
    hindi_para = (
        "नमस्ते दोस्तों, आज हम एक बहुत ही खास विषय पर बात करने जा रहे हैं। "
        "इस टूल की मदद से आप अपनी खुद की आवाज़ में हिंदी और अंग्रेज़ी ऑडियो बना सकते हैं। "
        "यह पूरी तरह से ओपन सोर्स है और आपके कंप्यूटर पर चलता है।"
    )
    chunks = chunk_text(hindi_para, max_chars=90)
    assert len(chunks) >= 3
    assert all(len(c) <= 95 for c in chunks)
