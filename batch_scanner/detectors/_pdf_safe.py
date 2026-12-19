"""Shared PyMuPDF safety guards against C-extension hangs and heap growth.

Three defensive invariants learned from multi-thousand-paper PMC OA sweeps:
1. Disable ``/StructTreeRoot`` in memory right after opening a PDF to bypass
   MuPDF 1.28's O(N^3) tagged-PDF BDC/MCID stall (e.g. Lancet PMC11703702
   dropping from 95s to 0.05s per page).
2. Skip dense multi-megabyte vector pages (``len(page.read_contents()) > 1 MB``)
   before calling ``page.get_text()`` or ``page.get_drawings()`` to prevent
   uninterruptible C-extension hangs (e.g. PMC11122111).
3. Shrink MuPDF's global C store cache (``pymupdf.TOOLS.store_shrink(100)``)
   after closing a document so long-running batch workers keep RSS flat.
"""

from __future__ import annotations

import pymupdf

MAX_PAGE_CONTENT_BYTES = 1_000_000
MAX_PDF_PAGES = 60


def disable_struct_tree(doc: pymupdf.Document) -> None:
    """Null out /StructTreeRoot in memory (never mutates file on disk)."""
    try:
        cat = doc.pdf_catalog()
        if cat:
            doc.xref_set_key(cat, "StructTreeRoot", "null")
    except Exception:
        pass


def page_stream_safe(
    page: pymupdf.Page, max_bytes: int = MAX_PAGE_CONTENT_BYTES
) -> bool:
    """Return True iff the page's content stream is within ``max_bytes``."""
    try:
        return len(page.read_contents()) <= max_bytes
    except Exception:
        return False


def shrink_store() -> None:
    """Release MuPDF's internal C-heap object cache."""
    try:
        pymupdf.TOOLS.store_shrink(100)
    except Exception:
        pass
