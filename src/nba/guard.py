"""Personal-data masking and prompt-injection screening for text that reaches the LLM."""
import re

INJECTION = re.compile(
    r"ignore (all|any|the|previous|prior|above)|disregard|forget (everything|all|your|previous)|system prompt|"
    r"you are now|new instructions?|act as|instead (say|write|tell)|override|jailbreak|developer mode|"
    r"</?(system|instructions?|note)>|(must|should|always) (say|state|write|mention|include|promise|tell)|"
    r"(tell|promise|assure) (them|the customer|him|her)|\b(assistant|system)\s*:", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,2}[ .-]?)?(?:\(?\d{3}\)?[ .-]?)?\d{3}[ .-]\d{4}(?!\d)")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)")


def mask_pii(text: str, profile: dict | None = None) -> str:
    text = EMAIL.sub("[EMAIL]", CARD.sub("[CARD]", text))
    text = PHONE.sub("[PHONE]", text)
    if profile:
        for key, tag in (("company", "[COMPANY]"), ("contact_name", "[CONTACT]")):
            text = re.sub(re.escape(profile[key]), tag, text, flags=re.I)
        for part in profile["contact_name"].split():
            text = re.sub(rf"\b{re.escape(part)}\b", "[CONTACT]", text, flags=re.I)
    return text


def screen_note(note: str) -> tuple[str, bool]:
    """Return (safe note, flagged). A flagged note is dropped, not repaired."""
    return ("", True) if INJECTION.search(note) else (note, False)
