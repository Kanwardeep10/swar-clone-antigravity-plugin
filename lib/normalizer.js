/**
 * Hindi, English, and Hinglish text detection, Indian number/currency/OTP
 * normalization, and sentence chunking for Swar Clone Voice Studio.
 */

const DEVANAGARI_DIGITS_MAP = {
  "०": "0",
  "१": "1",
  "२": "2",
  "३": "3",
  "४": "4",
  "५": "5",
  "६": "6",
  "७": "7",
  "८": "8",
  "९": "9",
};

const HINDI_0_TO_99 = [
  "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
  "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
  "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
  "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
  "चालीस", "इकतालीस", "बयालीस", "तैंतीस".replace("तैंतीस", "तैंतालीस"), "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
  "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
  "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
  "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
  "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
  "नब्बे", "इक्यानबे", "बानबे", "तिरानबे", "चौरानबे", "पचानबे", "छियानबे", "सत्तानबे", "अट्ठानबे", "निन्यानबे",
];

const ENGLISH_0_TO_19 = [
  "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
  "eighteen", "nineteen",
];

const ENGLISH_TENS = [
  "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

const HINDI_MONTHS = {
  1: "जनवरी", 2: "फ़रवरी", 3: "मार्च", 4: "अप्रैल", 5: "मई", 6: "जून",
  7: "जुलाई", 8: "अगस्त", 9: "सितंबर", 10: "अक्टूबर", 11: "नवंबर", 12: "दिसंबर",
};

const ENGLISH_MONTHS = {
  1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
  7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December",
};

const ROMAN_HINDI_MARKERS = new Set([
  "aap", "aapka", "aapki", "aaj", "abhi", "achha", "accha", "aur", "bahut",
  "bhi", "bhai", "chalo", "dekho", "dost", "hai", "hain", "ham", "hum", "hoon",
  "hun", "kaise", "kaisa", "kal", "karna", "karo", "kya", "kyun", "kyunki",
  "lekin", "main", "mera", "meri", "mere", "mujhe", "nahi", "nahin", "namaste",
  "par", "phir", "raha", "rahi", "rahe", "sab", "sahi", "samajh", "sirf",
  "theek", "thik", "toh", "tum", "tumhara", "wala", "wali", "yaar", "yahan",
  "yeh", "woh", "zaroor",
]);

function normalizeDevanagariDigits(text) {
  return text.replace(/[०-९]/g, (ch) => DEVANAGARI_DIGITS_MAP[ch] ?? ch);
}

export function detectLanguage(text) {
  const devaMatches = text.match(/[\u0900-\u097F]/g) || [];
  const latinWords = (text.match(/[A-Za-z]+/g) || []).map((w) => w.toLowerCase());
  const latinChars = latinWords.reduce((sum, w) => sum + w.length, 0);

  if (devaMatches.length > 0 && latinChars === 0) return "hi";
  if (devaMatches.length > 0 && latinChars > 0) {
    const ratio = latinChars / Math.max(1, devaMatches.length + latinChars);
    return ratio >= 0.15 ? "hinglish" : "hi";
  }
  if (latinWords.length > 0) {
    const hits = latinWords.filter((w) => ROMAN_HINDI_MARKERS.has(w)).length;
    if (hits >= 2 || (hits >= 1 && latinWords.length <= 4)) return "hinglish";
  }
  return "en";
}

export function intToHindiWords(n) {
  if (n < 0) return `माइनस ${intToHindiWords(-n)}`;
  if (n < 100) return HINDI_0_TO_99[n];
  const parts = [];
  let rem = n;
  if (rem >= 10_000_000) {
    const crore = Math.floor(rem / 10_000_000);
    rem %= 10_000_000;
    parts.push(`${intToHindiWords(crore)} करोड़`);
  }
  if (rem >= 100_000) {
    const lakh = Math.floor(rem / 100_000);
    rem %= 100_000;
    parts.push(`${intToHindiWords(lakh)} लाख`);
  }
  if (rem >= 1_000) {
    const thousand = Math.floor(rem / 1_000);
    rem %= 1_000;
    parts.push(`${intToHindiWords(thousand)} हज़ार`);
  }
  if (rem >= 100) {
    const hundred = Math.floor(rem / 100);
    rem %= 100;
    parts.push(`${HINDI_0_TO_99[hundred]} सौ`);
  }
  if (rem > 0) parts.push(HINDI_0_TO_99[rem]);
  return parts.join(" ");
}

export function intToEnglishWords(n) {
  if (n < 0) return `minus ${intToEnglishWords(-n)}`;
  if (n < 20) return ENGLISH_0_TO_19[n];
  if (n < 100) {
    const tens = Math.floor(n / 10);
    const rem = n % 10;
    return rem === 0 ? ENGLISH_TENS[tens] : `${ENGLISH_TENS[tens]} ${ENGLISH_0_TO_19[rem]}`;
  }
  if (n < 1_000) {
    const hundreds = Math.floor(n / 100);
    const rem = n % 100;
    const head = `${ENGLISH_0_TO_19[hundreds]} hundred`;
    return rem === 0 ? head : `${head} ${intToEnglishWords(rem)}`;
  }
  const parts = [];
  let rem = n;
  if (rem >= 10_000_000) {
    const crore = Math.floor(rem / 10_000_000);
    rem %= 10_000_000;
    parts.push(`${intToEnglishWords(crore)} crore`);
  }
  if (rem >= 100_000) {
    const lakh = Math.floor(rem / 100_000);
    rem %= 100_000;
    parts.push(`${intToEnglishWords(lakh)} lakh`);
  }
  if (rem >= 1_000) {
    const thousand = Math.floor(rem / 1_000);
    rem %= 1_000;
    parts.push(`${intToEnglishWords(thousand)} thousand`);
  }
  if (rem > 0) parts.push(intToEnglishWords(rem));
  return parts.join(" ");
}

function digitsToSpoken(digits, lang) {
  const clean = normalizeDevanagariDigits(digits);
  const table = lang === "hi" ? HINDI_0_TO_99 : ENGLISH_0_TO_19;
  return [...clean].filter((c) => c >= "0" && c <= "9").map((c) => table[Number(c)]).join(" ");
}

function numberToWords(raw, lang) {
  const cleaned = normalizeDevanagariDigits(raw).replace(/,/g, "");
  if (cleaned.includes(".")) {
    const [wholeStr, fracStr] = cleaned.split(".", 2);
    const whole = Number.parseInt(wholeStr || "0", 10);
    const wholeWords = lang === "hi" ? intToHindiWords(whole) : intToEnglishWords(whole);
    const pointWord = lang === "hi" ? "दशमलव" : "point";
    return `${wholeWords} ${pointWord} ${digitsToSpoken(fracStr, lang)}`.trim();
  }
  const val = Number.parseInt(cleaned, 10);
  if (Number.isNaN(val)) return raw;
  return lang === "hi" ? intToHindiWords(val) : intToEnglishWords(val);
}

export function chunkText(text, maxChars = 240) {
  const cleaned = text.replace(/\s+/g, " ").trim();
  if (!cleaned) return [];
  if (cleaned.length <= maxChars) return [cleaned];

  const sentences = cleaned.split(/(?<=[.!?।॥])\s+/);
  const chunks = [];
  let current = "";

  for (const rawSent of sentences) {
    const sent = rawSent.trim();
    if (!sent) continue;
    if (sent.length > maxChars) {
      if (current) {
        chunks.push(current);
        current = "";
      }
      const words = sent.split(" ");
      let buf = "";
      for (const w of words) {
        const cand = buf ? `${buf} ${w}` : w;
        if (cand.length <= maxChars) {
          buf = cand;
        } else {
          if (buf) chunks.push(buf);
          buf = w;
        }
      }
      if (buf) current = buf;
      continue;
    }
    const cand = current ? `${current} ${sent}` : sent;
    if (cand.length <= maxChars) {
      current = cand;
    } else {
      if (current) chunks.push(current);
      current = sent;
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

export function normalizeText(text, language = "auto", maxChunkChars = 240) {
  const original = String(text || "").trim();
  const detected = detectLanguage(original);
  const target = language === "auto" ? detected : String(language).toLowerCase();

  let numLang = "en";
  if (target === "hi") {
    numLang = "hi";
  } else if (target === "hinglish") {
    const devaCount = (original.match(/[\u0900-\u097F]/g) || []).length;
    const latinCount = (original.match(/[A-Za-z]/g) || []).length;
    numLang = devaCount > latinCount ? "hi" : "en";
  }

  let out = normalizeDevanagariDigits(original).replace(/\s+/g, " ").trim();

  // 1. OTP / PIN / CVV digit-by-digit
  out = out.replace(
    /\b(OTP|PIN|CVV|ओटीपी|पिन)([\s:\-]+)(\d{4,8})\b/gi,
    (_, prefix, sep, digits) => `${prefix}${sep}${digitsToSpoken(digits, numLang)}`
  );

  // 2. Indian currency
  out = out.replace(
    /(₹|Rs\.?|INR)\s*(\d[\d,]*(?:\.\d{1,2})?)/gi,
    (_, _sym, rawNum) => {
      const clean = rawNum.replace(/,/g, "");
      if (clean.includes(".")) {
        const [rsStr, paiseRaw] = clean.split(".", 2);
        const rsVal = Number.parseInt(rsStr || "0", 10);
        const paiseVal = Number.parseInt((paiseRaw + "0").slice(0, 2), 10);
        if (numLang === "hi") {
          return paiseVal > 0
            ? `${intToHindiWords(rsVal)} रुपये और ${intToHindiWords(paiseVal)} पैसे`
            : `${intToHindiWords(rsVal)} रुपये`;
        }
        return paiseVal > 0
          ? `${intToEnglishWords(rsVal)} rupees and ${intToEnglishWords(paiseVal)} paise`
          : `${intToEnglishWords(rsVal)} rupees`;
      }
      const val = Number.parseInt(clean, 10);
      if (numLang === "hi") return `${intToHindiWords(val)} रुपये`;
      return `${intToEnglishWords(val)} ${val === 1 ? "rupee" : "rupees"}`;
    }
  );

  // 3. USD currency
  out = out.replace(/\$\s*(\d[\d,]*(?:\.\d{1,2})?)/g, (_, rawNum) => {
    const words = numberToWords(rawNum, numLang);
    return numLang === "hi" ? `${words} डॉलर` : `${words} dollars`;
  });

  // 4. Dates DD/MM/YYYY
  out = out.replace(/\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\b/g, (full, d, m, y) => {
    const day = Number.parseInt(d, 10);
    const month = Number.parseInt(m, 10);
    const year = Number.parseInt(y, 10);
    if (day < 1 || day > 31 || month < 1 || month > 12) return full;
    if (numLang === "hi") {
      return `${intToHindiWords(day)} ${HINDI_MONTHS[month]} ${intToHindiWords(year)}`;
    }
    return `${intToEnglishWords(day)} ${ENGLISH_MONTHS[month]} ${intToEnglishWords(year)}`;
  });

  // 5. Times HH:MM AM/PM
  out = out.replace(/\b(\d{1,2}):(\d{2})\s*(AM|PM)?\b/gi, (_, h, m, mer = "") => {
    const hour = Number.parseInt(h, 10);
    const minute = Number.parseInt(m, 10);
    const up = mer.toUpperCase();
    if (numLang === "hi") {
      const hW = intToHindiWords(hour);
      const base = minute === 0 ? `${hW} बजे` : `${hW} बजकर ${intToHindiWords(minute)} मिनट`;
      if (up === "AM") return `सुबह ${base}`;
      if (up === "PM") return hour < 8 ? `शाम ${base}` : `रात ${base}`;
      return base;
    }
    const hW = intToEnglishWords(hour);
    const mW =
      minute === 0
        ? "o'clock"
        : minute < 10
          ? `oh ${intToEnglishWords(minute)}`
          : intToEnglishWords(minute);
    const merSpoken = up ? ` ${up[0]} ${up[1]}` : "";
    return `${hW} ${mW}${merSpoken}`.trim();
  });

  // 6. Percentages
  out = out.replace(/(\d[\d,]*(?:\.\d+)?)\s*%/g, (_, rawNum) => {
    const words = numberToWords(rawNum, numLang);
    return numLang === "hi" ? `${words} प्रतिशत` : `${words} percent`;
  });

  // 7. Common English abbreviations
  if (numLang === "en") {
    out = out
      .replace(/\bDr\./g, "Doctor")
      .replace(/\bMr\./g, "Mister")
      .replace(/\bMrs\./g, "Missus")
      .replace(/\bMs\./g, "Miss")
      .replace(/\bProf\./g, "Professor");
  }

  // 8. Standalone numbers
  out = out.replace(/\b\d[\d,]*(?:\.\d+)?\b/g, (raw) => {
    const plain = raw.replace(/,/g, "");
    if (!plain.includes(".") && plain.length >= 10) {
      return digitsToSpoken(plain, numLang);
    }
    return numberToWords(raw, numLang);
  });

  out = out.replace(/\s+/g, " ").trim();
  const chunks = chunkText(out, maxChunkChars);

  return {
    originalText: original,
    normalizedText: out,
    detectedLanguage: detected,
    targetLanguage: target,
    chunks,
  };
}
