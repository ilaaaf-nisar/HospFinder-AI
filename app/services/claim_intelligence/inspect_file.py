"""Bounded structural inspection worker. Run as an isolated Python subprocess."""
import io
import re
import sys
import warnings

MAX_PAGES = 50
MAX_PIXELS = 16_000_000
MAX_SIDE = 8000
FORBIDDEN_PDF_NAMES = {
    b"Encrypt", b"Prev", b"Filter", b"XRef", b"XRefStm", b"ObjStm", b"JavaScript", b"JS",
    b"OpenAction", b"AA", b"Launch", b"EmbeddedFiles", b"EmbeddedFile", b"Filespec", b"RichMedia",
    b"XFA", b"AcroForm", b"SubmitForm", b"ImportData", b"GoToR", b"URI",
}


def static_pdf_reader(data):
    from pypdf import PdfReader

    if not re.match(rb"%PDF-1\.[0-7][\r\n]", data) or data.count(b"%%EOF") != 1:
        raise ValueError
    match = re.search(rb"startxref[\x09\x0a\x0d\x20]+([0-9]{1,9})\s+%%EOF\s*\Z", data)
    if not match or not data.startswith(b"xref", int(match[1])):
        raise ValueError
    names = (re.sub(rb"#([0-9a-fA-F]{2})", lambda m: bytes([int(m[1], 16)]), item)
             for item in re.findall(rb"/([^\x00\s()[\]<>/{%}]+)", data))
    if any(item in FORBIDDEN_PDF_NAMES for item in names):
        raise ValueError
    reader = PdfReader(io.BytesIO(data), strict=True, root_object_recovery_limit=0,
                       xref_stream_maximum_entries=4096, xref_rebuild_maximum_entries=4096)
    if reader.is_encrypted:
        raise ValueError
    return reader


def pdf_pages(data):
    reader = static_pdf_reader(data)
    if not 0 < len(reader.pages) <= MAX_PAGES:
        raise ValueError
    for page in reader.pages:
        if not (0 < page.mediabox.width <= 4096 and 0 < page.mediabox.height <= 4096):
            raise ValueError
    return len(reader.pages)


def image_pages(data, kind):
    from PIL import Image, ImageFile

    if kind == "PNG" and not data.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"):
        raise ValueError
    if kind == "JPEG" and not data.endswith(b"\xff\xd9"):
        raise ValueError
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    with Image.open(io.BytesIO(data), formats=[kind]) as image:
        width, height = image.size
        if not (0 < width <= MAX_SIDE and 0 < height <= MAX_SIDE and width * height <= MAX_PIXELS):
            raise ValueError
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError
        image.verify()
    with Image.open(io.BytesIO(data), formats=[kind]) as image:
        image.load()
    return 1


if __name__ == "__main__":
    kind, limit = sys.argv[1], int(sys.argv[2])
    try:
        content = sys.stdin.buffer.read(limit + 1)
        if not 0 < len(content) <= limit:
            raise ValueError
        print(pdf_pages(content) if kind == "PDF" else image_pages(content, kind))
    except Exception:
        sys.exit(1)
