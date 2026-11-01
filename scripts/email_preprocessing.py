"""
Shared email text preprocessing for MailSentra's ham/spam model.

model_input() must be used identically when training and at inference, so the
model always sees text in the same shape as the application sends it:
"subject\\nbody" (see emails/local_model.py). Raw text is never modified in
the datasets; this only builds the string handed to the model.

Deliberately NOT done here: removing URLs or email addresses, removing
footers, or any cleanup that applies to one source only. Lower-casing is left
to the vectorizer.

The *_key() functions are for duplicate detection only.
"""

import re
import unicodedata

PREPROCESSING_VERSION = "1"

_SUBJECT_LINE = re.compile(r"^\s*subject\s*:[ \t]*([^\r\n]*)(?:\r\n|\r|\n)?", re.I)
_SPACES = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_NON_WORD = re.compile(r"[^\w]+")
_DIGITS = re.compile(r"\d+")


def split_subject(raw_text):
    """Split a stored email into (subject, body) if it starts with a 'Subject:' line."""
    match = _SUBJECT_LINE.match(raw_text)
    if not match:
        return "", raw_text
    return match.group(1), raw_text[match.end():]


def _clean(text):
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def model_input(subject, body):
    """The exact text given to the model, from a subject and a body (as the application has them)."""
    subject, body = _clean(subject), _clean(body)
    return f"{subject}\n{body}" if subject else body


def model_input_from_raw(raw_text):
    """model_input() for a stored email whose subject may be a leading 'Subject:' line."""
    return model_input(*split_subject(raw_text))


def canonical_key(raw_text):
    """Exact-duplicate key: NFKC, no 'Subject:' label, punctuation removed, whitespace collapsed, case-folded."""
    text = unicodedata.normalize("NFKC", raw_text)
    text = re.sub(r"^\s*subject\s*:\s*", "", text, flags=re.I)
    return " ".join(_NON_WORD.sub(" ", text).split()).casefold()


def template_key(raw_text):
    """canonical_key() with digits removed, to group template variants that differ only in numbers."""
    return " ".join(_DIGITS.sub(" ", canonical_key(raw_text)).split())


def shingles(raw_text, size=5):
    """Word n-gram shingles of the canonical key, for near-duplicate detection."""
    words = canonical_key(raw_text).split()
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}
