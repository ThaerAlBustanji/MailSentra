from functools import wraps
from io import BytesIO

from django.core.files.uploadedfile import InMemoryUploadedFile
from django.core.files.uploadhandler import FileUploadHandler, SkipFile
from django.views.decorators.csrf import csrf_exempt, csrf_protect


class InMemoryEmailUploadHandler(FileUploadHandler):
    """
    Keep uploaded email files in memory only, never in a temporary file, and
    skip any file larger than ``max_bytes`` (its name is recorded in
    ``oversized`` so the form can report it).
    """

    def __init__(self, request=None, max_bytes=0):
        super().__init__(request)
        self.max_bytes = max_bytes
        self.oversized = []

    def new_file(self, *args, **kwargs):
        super().new_file(*args, **kwargs)
        self.buffer = BytesIO()

    def receive_data_chunk(self, raw_data, start):
        if start + len(raw_data) > self.max_bytes:
            self.oversized.append(self.file_name)
            self.buffer = None
            raise SkipFile()
        self.buffer.write(raw_data)

    def file_complete(self, file_size):
        self.buffer.seek(0)
        return InMemoryUploadedFile(
            file=self.buffer,
            field_name=self.field_name,
            name=self.file_name,
            content_type=self.content_type,
            size=file_size,
            charset=self.charset,
            content_type_extra=self.content_type_extra,
        )


def in_memory_uploads(max_bytes):
    """
    Decorate a view so POSTed files are handled by InMemoryEmailUploadHandler.

    Upload handlers must be replaced before anything reads request.POST, and the
    CSRF middleware reads it. So the middleware check is skipped and the same
    check runs via csrf_protect, after the handler swap.
    """

    def decorator(view):
        protected = csrf_protect(view)

        @csrf_exempt
        @wraps(view)
        def wrapper(request, *args, **kwargs):
            if request.method == "POST":
                request.upload_handlers = [InMemoryEmailUploadHandler(request, max_bytes=max_bytes)]
            return protected(request, *args, **kwargs)

        return wrapper

    return decorator
