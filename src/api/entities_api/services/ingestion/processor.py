"""Bounded document extraction; page and line numbers are one-based."""

import codecs
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

MAX_CHARS = 512
MAX_CHUNKS = 100_000
MAX_SOURCE_BYTES = 100 * 1024 * 1024
MAX_OFFICE_EXPANDED_BYTES = 256 * 1024 * 1024
TEXT_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".rst",
        ".c",
        ".cpp",
        ".cs",
        ".go",
        ".java",
        ".js",
        ".ts",
        ".php",
        ".py",
        ".rb",
        ".sh",
        ".tex",
        ".html",
        ".css",
        ".json",
    }
)
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".csv", ".docx", ".pptx"}


@dataclass(frozen=True)
class Chunk:
    text: str
    metadata: dict


def source_suffix(filename):
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("Unsupported document type.")
    return suffix


def _split(text, fits):
    """Split without tokenizer decoding or silently truncating source text."""
    text = text.strip()
    if not text:
        return
    if len(text) <= MAX_CHARS and fits(text):
        yield text
        return
    if len(text) <= 1:
        raise ValueError("Text cannot fit the embedding model.")
    midpoint = (
        min(MAX_CHARS, len(text) // 2) if len(text) <= MAX_CHARS * 2 else MAX_CHARS
    )
    boundary = text.rfind(" ", midpoint // 2, midpoint + 1)
    cut = boundary if boundary > 0 else midpoint
    # Iteration prevents recursion growing with a long unbroken input.
    while text:
        prefix = text[:cut]
        remainder = text[cut:].lstrip()
        if prefix.strip():
            if len(prefix) <= MAX_CHARS and fits(prefix.strip()):
                yield prefix.strip()
            else:
                yield from _split(prefix, fits)
        text = remainder
        if not text:
            break
        if len(text) <= MAX_CHARS:
            yield from _split(text, fits)
            break
        boundary = text.rfind(" ", MAX_CHARS // 2, MAX_CHARS + 1)
        cut = boundary if boundary > 0 else MAX_CHARS


def _pdf_chunks(path, fits):
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            if number > 10_000:
                raise ValueError("Document page limit exceeded.")
            try:
                lines = sorted(page.extract_text_lines(), key=lambda line: line["top"])
                buffer = []
                numbers = []
                for line_number, line in enumerate(lines, start=1):
                    for piece in _split(line.get("text", ""), fits):
                        candidate = "\n".join([*buffer, piece])
                        if buffer and (
                            len(candidate) > MAX_CHARS or not fits(candidate)
                        ):
                            yield Chunk(
                                "\n".join(buffer),
                                {"page": number, "lines": list(dict.fromkeys(numbers))},
                            )
                            buffer, numbers = [], []
                        buffer.append(piece)
                        numbers.append(line_number)
                if buffer:
                    yield Chunk(
                        "\n".join(buffer),
                        {"page": number, "lines": list(dict.fromkeys(numbers))},
                    )
            finally:
                page.close()


def _text_encoding(path):
    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    try:
        with path.open("rb") as stream:
            while block := stream.read(65536):
                decoder.decode(block)
            decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return "latin-1"
    return "utf-8-sig"


def _plain_chunks(path, fits):
    with path.open(encoding=_text_encoding(path)) as stream:
        while block := stream.read(8192):
            for piece in _split(block, fits):
                yield Chunk(piece, {})


def _csv_chunks(path, fits):
    with path.open(newline="", encoding=_text_encoding(path)) as stream:
        for number, row in enumerate(csv.DictReader(stream), start=2):
            text = (row.get("description") or "").strip()
            if not text:
                text = json.dumps(row, ensure_ascii=False)
            for piece in _split(text, fits):
                yield Chunk(piece, {"csv_row": number})


def _office_chunks(path, fits):
    with ZipFile(path) as archive:
        if (
            sum(item.file_size for item in archive.infolist())
            > MAX_OFFICE_EXPANDED_BYTES
        ):
            raise ValueError("Expanded office document exceeds limit.")
    if path.suffix == ".docx":
        from docx import Document

        document = Document(str(path))
        for paragraph in document.paragraphs:
            for piece in _split(paragraph.text, fits):
                yield Chunk(piece, {})
        for table in document.tables:
            for row in table.rows:
                for piece in _split(" | ".join(cell.text for cell in row.cells), fits):
                    yield Chunk(piece, {})
    else:
        from pptx import Presentation

        for number, slide in enumerate(Presentation(str(path)).slides, start=1):
            for shape in slide.shapes:
                for piece in _split(getattr(shape, "text", ""), fits):
                    yield Chunk(piece, {"slide": number})


def iter_chunks(path, fits):
    path = Path(path)
    suffix = source_suffix(path.name)
    if not 0 < path.stat().st_size <= MAX_SOURCE_BYTES:
        raise ValueError("Document size outside supported range.")
    parser = {
        ".pdf": _pdf_chunks,
        ".csv": _csv_chunks,
        ".docx": _office_chunks,
        ".pptx": _office_chunks,
    }.get(suffix, _plain_chunks)
    count = 0
    for chunk in parser(path, fits):
        count += 1
        if count > MAX_CHUNKS:
            raise ValueError("Document chunk limit exceeded.")
        yield chunk
    if not count:
        raise ValueError("Document contains no extractable text.")
