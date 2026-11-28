"""PDF text extraction."""

import io

from pypdf import PdfReader
from pypdf.errors import PyPdfError


class PdfError(ValueError):
    """Raised when an upload cannot be used; the message is safe to show users."""


def extract_pages(data: bytes, max_pages: int) -> list[str]:
    """Return the text of each page. Raises PdfError with a user-facing reason."""
    if not data.startswith(b"%PDF-"):
        raise PdfError("That file is not a PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfError("That PDF is password-protected.")
        page_count = len(reader.pages)
        if page_count > max_pages:
            raise PdfError(
                f"That PDF has {page_count} pages; the limit is {max_pages}."
            )
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfError:
        raise
    except (PyPdfError, ValueError, KeyError, OSError) as exc:
        raise PdfError("That PDF could not be read. It may be damaged.") from exc

    if not any(page.strip() for page in pages):
        raise PdfError(
            "No text was found in that PDF. Scanned documents need OCR first."
        )
    return pages
