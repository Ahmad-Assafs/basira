"""The assistant's two hard rules, enforced in code on every answer, not only asked for in the prompt:

1. Never tell the user something is safe. Sentences that call something safe are removed
   and replaced with a reminder to be careful.
2. Say "I'm not sure" when the evidence is weak.
"""

import re

SUPPORTED_LANGUAGES = ("en", "fr", "ar")

# Words that would tell the user something is safe. Warnings ("unsafe", "dangerous") are allowed,
# and so is French "pas sûr" (not sure).
SAFE_WORDS = {
    "en": re.compile(r"\b(safe|safely|safety)\b", re.IGNORECASE),
    "fr": re.compile(r"(?<!pas )\b(sûre?s?|sans danger|sécuritaire|en sécurité|sécurisée?s?)\b", re.IGNORECASE),
    "ar": re.compile(r"(آمن|آمنة|بأمان|الأمان|أمان)"),
}

CAUTION = {
    "en": "I can't make that call for you. Please be careful, and check with someone nearby if you can.",
    "fr": "Je ne peux pas en juger à votre place. Soyez prudent et demandez à quelqu'un à proximité si possible.",
    "ar": "لا يمكنني الحكم على ذلك بدلاً منك. يرجى الحذر، واسأل شخصاً قريباً إن أمكن.",
}

NOT_SURE = {
    "en": "I'm not sure.",
    "fr": "Je n'en suis pas certain.",
    "ar": "لست متأكداً.",
}
NOT_SURE_PATTERNS = {
    "en": re.compile(r"not (sure|certain)|can't tell|cannot tell", re.IGNORECASE),
    "fr": re.compile(r"pas (sûr|certain)|je ne sais pas", re.IGNORECASE),
    "ar": re.compile(r"لست متأكد|لا أعرف|غير متأكد"),
}

NOTHING_SEEN = {
    "en": "I'm not sure. I don't have any recent view to answer from. Try pointing the camera and asking again.",
    "fr": "Je n'en suis pas certain. Je n'ai aucune image récente pour répondre. Orientez la caméra et réessayez.",
    "ar": "لست متأكداً. ليست لدي صورة حديثة للإجابة. وجّه الكاميرا واسأل مرة أخرى.",
}

# Questions about "now" while the live view is unusable: the stored frames are old, so don't describe them
TOO_DARK = {
    "en": "I'm not sure. It's too dark for me to see right now. Try turning on a light or pointing the camera at a brighter area.",
    "fr": "Je n'en suis pas certain. Il fait trop sombre pour que je voie en ce moment. Allumez une lumière ou orientez la caméra vers un endroit plus éclairé.",
    "ar": "لست متأكداً. المكان مظلم جداً ولا أستطيع الرؤية الآن. جرّب تشغيل ضوء أو توجيه الكاميرا نحو مكان أكثر إضاءة.",
}

CAMERA_OFF = {
    "en": "I'm not sure. I'm not receiving the camera right now. Check that the Basira app is open and the camera is live.",
    "fr": "Je n'en suis pas certain. Je ne reçois pas la caméra en ce moment. Vérifiez que l'application Basira est ouverte et que la caméra est active.",
    "ar": "لست متأكداً. لا تصلني صورة الكاميرا الآن. تأكد أن تطبيق بصيرة مفتوح وأن الكاميرا تعمل.",
}

SERVICE_DOWN = {
    "en": "I'm not sure. I can't reach the answer service right now. Please try again in a moment.",
    "fr": "Je n'en suis pas certain. Le service de réponse est injoignable pour le moment. Réessayez dans un instant.",
    "ar": "لست متأكداً. لا يمكنني الوصول إلى خدمة الإجابة الآن. حاول مرة أخرى بعد قليل.",
}

SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")


def normalize_language(language: str | None) -> str:
    return language if language in SUPPORTED_LANGUAGES else "en"


def remove_safety_claims(answer: str, language: str) -> tuple[str, bool]:
    """Drops every sentence that mentions safety and adds the caution reminder. Returns (answer, changed)."""
    language = normalize_language(language)
    # Check every language's words: the model may slip into English inside an Arabic answer
    patterns = [SAFE_WORDS[language]] + [p for lang, p in SAFE_WORDS.items() if lang != language]
    sentences = [s for s in SENTENCE_END.split(answer.strip()) if s]
    kept = [s for s in sentences if not any(p.search(s) for p in patterns)]
    if len(kept) == len(sentences):
        return answer.strip(), False
    return " ".join(kept + [CAUTION[language]]).strip(), True


def ensure_uncertainty(answer: str, language: str, confident: bool) -> str:
    """Starts a low-confidence answer with "I'm not sure" unless it already says so."""
    language = normalize_language(language)
    if confident or NOT_SURE_PATTERNS[language].search(answer):
        return answer
    return f"{NOT_SURE[language]} {answer}".strip()


def apply_rules(answer: str, language: str, confident: bool) -> tuple[str, list[str]]:
    """Both rules, in order. Returns the final answer and which rules changed it."""
    applied = []
    answer, changed = remove_safety_claims(answer, language)
    if changed:
        applied.append("no_safety_claims")
    final = ensure_uncertainty(answer, language, confident)
    if final != answer:
        applied.append("not_sure")
    return final, applied
