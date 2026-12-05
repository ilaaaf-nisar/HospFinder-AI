"""Isolated bounded document worker entry point, with a trusted absolute repo path."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.schemas.document_extraction import ExtractionRequest
from app.services.claim_intelligence.document_text import ExtractionConfig, extract_local
from app.services.claim_intelligence.image_preprocess import ImageOptions
from app.services.claim_intelligence.ocr import Tesseract
from app.services.claim_intelligence.validation import MAX_UPLOAD_BYTES


def main():
    request = ExtractionRequest.model_validate_json(sys.argv[1])
    options = json.loads(sys.argv[2])
    options["image"] = ImageOptions(**options["image"])
    options["languages"] = tuple(options["languages"])
    if "sparse_ocr_psms" in options:
        options["sparse_ocr_psms"] = tuple(options["sparse_ocr_psms"])
    config = ExtractionConfig(**options)
    engine = Tesseract(config.tesseract_path,cwd=Path.cwd(),languages=config.languages,tessdata=config.tessdata)
    content = sys.stdin.buffer.read(MAX_UPLOAD_BYTES+1)
    output = extract_local(request,content,config,engine).model_dump_json().encode("utf-8")
    sys.stdout.buffer.write(output)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit(1)
