from dataclasses import replace

from django import forms

from .parsing import EmailParseError, decode_text_bytes, parse_eml_bytes, parse_text

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_FILE_LABEL = "10 MB"
MAX_TEXT_CHARS = 500_000
MAX_HEADER_CHARS = 1_000
MAX_ATTACHMENTS = 100
ALLOWED_EXTENSIONS = (".eml", ".txt")

INPUT_MODES = [("upload", "Upload file"), ("paste", "Paste email")]
ENGINES = [("local", "Local AI model"), ("external", "External AI")]


class EmailInputForm(forms.Form):
    """An optional email source (uploaded file or pasted raw text) to extract details from."""

    input_mode = forms.ChoiceField(choices=INPUT_MODES, required=False)
    email_file = forms.FileField(required=False, allow_empty_file=True)
    email_text = forms.CharField(required=False, strip=False)

    def __init__(self, *args, oversized_files=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.oversized_files = oversized_files
        self.parsed = None

    @property
    def selected_mode(self):
        value = self["input_mode"].value()
        return value if value in dict(INPUT_MODES) else "upload"

    def clean(self):
        cleaned = super().clean()
        mode = cleaned.get("input_mode") or "upload"

        if mode == "paste":
            field, parse = "email_text", self._parse_pasted
        else:
            field, parse = "email_file", self._parse_upload
        if field not in self.errors:
            try:
                parsed = parse(cleaned.get(field))
                if len(parsed.body) > MAX_TEXT_CHARS:
                    raise forms.ValidationError(
                        f"The extracted body is {len(parsed.body):,} characters. The limit is {MAX_TEXT_CHARS:,}."
                    )
                self.parsed = parsed
            except forms.ValidationError as error:
                self.add_error(field, error)
        return cleaned

    def _parse_pasted(self, text):
        if not text or not text.strip():
            raise forms.ValidationError("Paste the email content before extracting its details.")
        if len(text) > MAX_TEXT_CHARS:
            raise forms.ValidationError(
                f"The pasted content is {len(text):,} characters. The limit is {MAX_TEXT_CHARS:,}."
            )
        try:
            return parse_text(text)
        except EmailParseError as error:
            raise forms.ValidationError(f"The pasted content couldn’t be read as an email: {error}")

    def _parse_upload(self, upload):
        if self.oversized_files:
            raise forms.ValidationError(
                f"“{self.oversized_files[0]}” is larger than {MAX_FILE_LABEL}."
            )
        if upload is None:
            raise forms.ValidationError("Choose an .eml or .txt file, or switch to Paste email.")

        name = upload.name
        extension = name.lower().rsplit(".", 1)[-1] if "." in name else ""
        if f".{extension}" not in ALLOWED_EXTENSIONS:
            raise forms.ValidationError(f"“{name}” isn’t supported. Choose an .eml or .txt file.")
        if upload.size == 0:
            raise forms.ValidationError(f"“{name}” is empty. Choose a file that contains the email.")
        if upload.size > MAX_FILE_BYTES:
            raise forms.ValidationError(f"“{name}” is larger than {MAX_FILE_LABEL}.")

        data = upload.read()
        try:
            if extension == "eml":
                parsed = parse_eml_bytes(data)
            else:
                parsed = parse_text(decode_text_bytes(data))
        except EmailParseError as error:
            raise forms.ValidationError(f"“{name}” couldn’t be read as an email: {error}")
        return replace(parsed, source="file", filename=name)


class EmailDetailsForm(forms.Form):
    """The email details the user reviewed or typed, plus the engine choice."""

    sender = forms.CharField(required=False, max_length=MAX_HEADER_CHARS)
    subject = forms.CharField(required=False, max_length=MAX_HEADER_CHARS)
    body = forms.CharField(required=False, strip=False)
    attachments = forms.Field(required=False, widget=forms.MultipleHiddenInput)
    source = forms.CharField(required=False, max_length=255)
    engine = forms.ChoiceField(choices=ENGINES, required=False)
    external_consent = forms.BooleanField(required=False)

    @staticmethod
    def values_from(data):
        """Submitted values, for redisplay as initial data without validating them."""
        return {
            "sender": data.get("sender", ""),
            "subject": data.get("subject", ""),
            "body": data.get("body", ""),
            "attachments": data.getlist("attachments"),
            "source": data.get("source", ""),
            "engine": data.get("engine", ""),
            "external_consent": bool(data.get("external_consent")),
        }

    @property
    def selected_engine(self):
        value = self["engine"].value()
        return value if value in dict(ENGINES) else "local"

    def clean_body(self):
        body = self.cleaned_data["body"].replace("\r\n", "\n").strip()
        if not body:
            raise forms.ValidationError("Add the email body, or upload or paste an email to fill it in.")
        if len(body) > MAX_TEXT_CHARS:
            raise forms.ValidationError(f"The body is {len(body):,} characters. The limit is {MAX_TEXT_CHARS:,}.")
        return body

    def clean_attachments(self):
        names = [str(name).strip()[:255] for name in self.cleaned_data["attachments"] or []]
        return tuple(name for name in names if name)[:MAX_ATTACHMENTS]

    def clean_engine(self):
        return self.cleaned_data["engine"] or "local"

    def clean(self):
        cleaned = super().clean()
        if cleaned.get("engine") == "external" and not cleaned.get("external_consent"):
            self.add_error("external_consent", "Confirm the External AI notice to continue.")
        return cleaned
