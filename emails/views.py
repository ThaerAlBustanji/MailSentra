import secrets
from dataclasses import asdict

from django.core.cache import cache
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from . import groq, local_model
from .forms import ENGINES, MAX_FILE_BYTES, MAX_FILE_LABEL, MAX_TEXT_CHARS, EmailDetailsForm, EmailInputForm
from .parsing import PREVIEW_CHARS
from .uploads import in_memory_uploads

# Submitted details are kept only in the in-memory cache, for a short time.
# The session holds just a random token pointing at them, never the content.
ANALYSIS_TTL_SECONDS = 15 * 60
SESSION_KEY = "analysis_token"
CACHE_PREFIX = "mailsentra:analysis:"


@in_memory_uploads(MAX_FILE_BYTES)
@require_http_methods(["GET", "POST"])
def home(request):
    source_form = EmailInputForm()
    details_form = EmailDetailsForm()
    parsed = None

    if request.method == "POST":
        # "Extract details": fill the details from an uploaded file or pasted source.
        handler = request.upload_handlers[0]
        source_form = EmailInputForm(request.POST, request.FILES, oversized_files=handler.oversized)
        initial = EmailDetailsForm.values_from(request.POST)
        if source_form.is_valid():
            parsed = source_form.parsed
            initial.update({
                "sender": parsed.sender,
                "subject": parsed.subject,
                "body": parsed.body,
                "attachments": list(parsed.attachments),
                "source": parsed.filename if parsed.source == "file" else "Pasted email source",
            })
        details_form = EmailDetailsForm(initial=initial)
    elif request.GET.get("edit"):
        stored = _load_analysis(request)
        if stored:
            details_form = EmailDetailsForm(initial=stored)

    return _render_home(request, source_form, details_form, parsed)


@in_memory_uploads(MAX_FILE_BYTES)
@require_POST
def analyze(request):
    details_form = EmailDetailsForm(request.POST)
    source_form = EmailInputForm(initial={"input_mode": request.POST.get("input_mode")})
    if not details_form.is_valid():
        return _render_home(request, source_form, details_form)

    data = details_form.cleaned_data
    analysis = None
    # The form has already enforced consent for External AI.
    if data["engine"] == "external" and data["external_consent"]:
        engine = groq
    elif data["engine"] == "local":
        engine = local_model
    else:
        engine = None
    if engine:
        try:
            analysis = asdict(engine.analyze_email(data["sender"], data["subject"], data["body"]))
        except groq.AnalysisError as error:
            return _render_home(request, source_form, details_form, analysis_error=str(error))

    _store_analysis(request, {**data, "analysis": analysis})
    return redirect("emails:results")


@never_cache
@require_GET
def results(request):
    email = _load_analysis(request)
    context = {
        "email": email,
        "analysis": email.get("analysis") if email else None,
        "engine_label": dict(ENGINES).get(email["engine"], "") if email else "",
        "body_preview": email["body"][:PREVIEW_CHARS] if email else "",
        "body_truncated": bool(email) and len(email["body"]) > PREVIEW_CHARS,
        "ttl_minutes": ANALYSIS_TTL_SECONDS // 60,
    }
    return render(request, "emails/results.html", context)


def _render_home(request, source_form, details_form, parsed=None, analysis_error=""):
    errors = details_form.errors
    other_errors = source_form.non_field_errors() + errors.get("engine", []) + errors.get("attachments", [])
    context = {
        "form": source_form,
        "details": details_form,
        "parsed": parsed,
        "mode": source_form.selected_mode,
        "engine": details_form.selected_engine,
        "other_error": analysis_error or (other_errors[0] if other_errors else ""),
        "max_file_bytes": MAX_FILE_BYTES,
        "max_file_label": MAX_FILE_LABEL,
        "max_text_chars": MAX_TEXT_CHARS,
    }
    return render(request, "emails/home.html", context)


def _store_analysis(request, data):
    previous = request.session.get(SESSION_KEY)
    if previous:
        cache.delete(CACHE_PREFIX + previous)
    token = secrets.token_urlsafe(24)
    cache.set(CACHE_PREFIX + token, dict(data), ANALYSIS_TTL_SECONDS)
    request.session[SESSION_KEY] = token


def _load_analysis(request):
    token = request.session.get(SESSION_KEY)
    return cache.get(CACHE_PREFIX + token) if token else None
