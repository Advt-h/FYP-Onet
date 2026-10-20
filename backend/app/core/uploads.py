"""Shared request-layer validation for the routes that accept a resume PDF.

Everything the client tells us about the file is attacker-controlled: the
Content-Type header, the filename, and the declared length. So none of them
are trusted here. The body is read under a hard byte cap and then checked
against the PDF magic number in the bytes themselves.

Used by both /resume/upload and the /agent/* routes so the three of them
can't drift apart on what counts as an acceptable upload.
"""

from fastapi import HTTPException, UploadFile, status

from app.core.config import settings

# Starlette has renamed its 413 constant across versions
# (HTTP_413_REQUEST_ENTITY_TOO_LARGE -> HTTP_413_CONTENT_TOO_LARGE), so the
# literal is used here rather than pinning this module to one spelling.
HTTP_413_PAYLOAD_TOO_LARGE = 413

PDF_MAGIC = b"%PDF-"

# The PDF spec permits the %PDF- header to sit at a small offset rather than
# byte 0, and real exporters do occasionally emit leading bytes. Scanning a
# 1 KB window matches what actual PDF readers tolerate, so this rejects
# genuine non-PDFs without bouncing valid resumes from odd generators.
_MAGIC_SEARCH_WINDOW = 1024

_CHUNK_SIZE = 64 * 1024


async def read_pdf_upload(file: UploadFile) -> bytes:
    """Read `file` fully into memory, refusing anything oversized or not a PDF.

    Reads in chunks and aborts the moment the cap is exceeded. This is the
    point of the function: a bare `await file.read()` buffers the entire body
    before any check can run, so a size limit applied afterwards has already
    paid the memory cost it was meant to prevent.
    """
    chunks: list[bytes] = []
    total = 0

    while True:
        chunk = await file.read(_CHUNK_SIZE)
        if not chunk:
            break

        total += len(chunk)
        if total > settings.MAX_UPLOAD_BYTES:
            limit_mb = settings.MAX_UPLOAD_BYTES // (1024 * 1024)
            raise HTTPException(
                status_code=HTTP_413_PAYLOAD_TOO_LARGE,
                detail=f"Resume is larger than the {limit_mb} MB limit. Upload a smaller PDF.",
            )

        chunks.append(chunk)

    content = b"".join(chunks)

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    # Checked against the file's own bytes, not file.content_type -- that is
    # just a header the client writes, so the previous
    # `content_type != "application/pdf"` check stopped only honest clients.
    if PDF_MAGIC not in content[:_MAGIC_SEARCH_WINDOW]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported.",
        )

    return content
