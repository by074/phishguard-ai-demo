"""Local lexical observations about an email, independent of its classifier."""

import ipaddress
import re
from typing import NamedTuple
from urllib.parse import urlsplit

from app.predictor import Email


class WarningSign(NamedTuple):
    title: str
    detail: str


RULES = (
    (r"\b(?:urgent|immediately|act now|final notice|last chance|within \d+ hours?)\b",
     "Urgent language", "The wording asks the recipient to act quickly."),
    (r"\b(?:account|access|service)\b[^.!?\n]{0,60}\b(?:suspend(?:ed|sion)?|lock(?:ed)?|terminat(?:ed|ion|e))\b",
     "Account suspension threat", "The wording mentions loss of account access."),
    (r"\b(?:verify|confirm|enter|send|provide|reset)\b[^.!?\n]{0,48}\b(?:password|credentials|passcode|login details)\b",
     "Credential request", "The email asks about passwords, passcodes, or login details."),
    (r"\b(?:click|follow|tap|open)\b[^.!?\n]{0,32}\b(?:here|link|button|url)\b",
     "Link request", "The wording directs the recipient to a link or button."),
    (r"\b(?:pay now|payment due (?:today|immediately)|wire transfer|gift cards?)\b",
     "Payment pressure", "The email mentions immediate payment or an unusual payment method."),
    (r"\b(?:verify|confirm|enter|send|provide|share)\b[^.!?\n]{0,48}\b(?:social security|bank (?:details|account)|credit card|verification code)\b",
     "Sensitive information request", "The wording asks for personal or financial information."),
)
COMPILED_RULES = tuple((re.compile(pattern, re.IGNORECASE), WarningSign(title, detail))
                       for pattern, title, detail in RULES)
URL_PATTERN = re.compile(r"\bhttps?://[^\s<>\x22\x27]+", re.IGNORECASE)


def unusual_url(url: str) -> bool:
    try:
        parsed = urlsplit(url.rstrip(".,;!)"))
        hostname = parsed.hostname
        if not hostname:
            return False
        if parsed.username is not None or any(part.startswith("xn--") for part in hostname.split(".")):
            return True
        ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return True


def find_warning_signs(email: Email) -> list[WarningSign]:
    text = f"{email.subject}\n{email.body}"
    signs = [sign for pattern, sign in COMPILED_RULES if pattern.search(text)]
    urls = (match.group() for match in URL_PATTERN.finditer(text))
    if any(unusual_url(url) for url in urls):
        signs.append(WarningSign(
            "Unusual URL structure",
            "A URL contains an IP address, an internationalized hostname, or embedded user information. "
            "Review it independently before opening it.",
        ))
    return signs
