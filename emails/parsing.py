"""
Turn raw email input (pasted text or an uploaded .eml/.txt file) into a preview.

Only the standard library ``email`` package is used. Everything happens in
memory: nothing is stored, links are never followed, and attachments are only
listed by name, never decoded or opened.
"""

import codecs
import email
import re
from dataclasses import dataclass
from email import policy
from email.header import decode_header, make_header
from html.parser import HTMLParser

PREVIEW_CHARS = 20_000

# RFC 5322 field name: printable ASCII except ":" and space.
_HEADER_LINE = re.compile(r"^[!-9;-~]+:")
_KNOWN_HEADERS = {
    "from", "to", "cc", "subject", "date", "sender", "reply-to", "message-id",
    "received", "return-path", "delivered-to", "mime-version", "content-type",
    "authentication-results", "dkim-signature",
}


class EmailParseError(Exception):
    """The input could not be read as an email message."""


@dataclass(frozen=True)
class ParsedEmail:
    sender: str = ""
    subject: str = ""
    body: str = ""
    body_format: str = "plain"  # "plain", "html" (converted to text) or "none"
    attachments: tuple = ()
    has_headers: bool = False
    source: str = "paste"  # "paste" or "file"
    filename: str = ""

    @property
    def preview_body(self):
        return self.body[:PREVIEW_CHARS]

    @property
    def is_truncated(self):
        return len(self.body) > PREVIEW_CHARS


def parse_eml_bytes(data):
    """Parse the raw bytes of an .eml file."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return parse_text(decode_text_bytes(data))
    if b"\x00" in data:
        raise EmailParseError("it appears to be a binary file, not an email message.")

    message = email.message_from_bytes(data, policy=policy.default)
    if not message.keys():
        raise EmailParseError("no email headers were found.")
    return _from_message(message)


def parse_text(text):
    """Parse pasted or .txt email text. Headers are read when the text starts with them."""
    if not text.strip():
        raise EmailParseError("it is empty.")
    if _starts_with_headers(text):
        message = email.message_from_string(text.lstrip("\r\n"), policy=policy.default)
        return _from_message(message, from_text=True)
    return ParsedEmail(body=_normalize(text))


def decode_text_bytes(data):
    """Decode a text file: UTF-16 or UTF-8 (with or without BOM), else Windows-1252."""
    if b"\x00" in data and not data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        raise EmailParseError("it appears to be a binary file, not text.")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def html_to_text(html):
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    lines = [" ".join(line.split()) for line in "".join(parser.parts).splitlines()]
    # Keep paragraph breaks, but never more than one blank line in a row.
    out = []
    for line in lines:
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip()


# Internals ------------------------------------------------------------------


def _starts_with_headers(text):
    lines = text.lstrip("\r\n").splitlines()
    if lines and lines[0].startswith("From "):  # mbox separator line
        lines = lines[1:]
    names = set()
    for line in lines:
        if not line.strip():
            break
        if line[0] in " \t":  # folded continuation of the previous header
            continue
        if not _HEADER_LINE.match(line):
            break
        names.add(line.split(":", 1)[0].lower())
    return bool(names & _KNOWN_HEADERS)


def _from_message(message, from_text=False):
    try:
        body, body_format = _body(message, from_text)
    except Exception:
        raise EmailParseError("its body could not be decoded.") from None
    return ParsedEmail(
        sender=_header(message, "From"),
        subject=_header(message, "Subject"),
        body=body,
        body_format=body_format,
        attachments=_attachment_names(message),
        has_headers=True,
    )


def _header(message, name):
    try:
        value = message.get(name)
        text = "" if value is None else str(value)
    except Exception:
        # Malformed header: fall back to the raw value and decode it leniently.
        raw = next((v for k, v in message.raw_items() if k.lower() == name.lower()), "")
        try:
            text = str(make_header(decode_header(raw)))
        except Exception:
            text = raw
    return " ".join(text.split())


def _body(message, from_text):
    part = message.get_body(preferencelist=("plain", "html"))
    if part is None:
        return "", "none"
    text = _part_text(part, from_text)
    if part.get_content_subtype() == "html":
        return html_to_text(text), "html"
    return _normalize(text), "plain"


def _part_text(part, from_text):
    if from_text:
        # Parsed from a str: non-ASCII 7bit/8bit content is already Unicode.
        raw = part.get_payload()
        encoding = str(part.get("content-transfer-encoding", "")).strip().lower()
        if isinstance(raw, str) and not raw.isascii() and encoding not in ("base64", "quoted-printable"):
            return raw

    payload = part.get_payload(decode=True) or b""
    for charset in (part.get_content_charset(), "utf-8"):
        if not charset:
            continue
        try:
            return payload.decode(charset)
        except (LookupError, UnicodeDecodeError):
            continue  # unknown or wrong charset label: try the next candidate
    return payload.decode("cp1252", errors="replace")


def _attachment_names(message):
    try:
        return tuple(
            part.get_filename() or part.get_content_type()
            for part in message.iter_attachments()
        )
    except Exception:
        return ()


def _normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


class _HTMLText(HTMLParser):
    BLOCK_TAGS = {
        "p", "div", "br", "tr", "li", "ul", "ol", "table", "blockquote", "hr",
        "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "header", "footer",
    }
    SKIP_TAGS = {"script", "style", "title", "noscript", "template"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        elif tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
        elif tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)
