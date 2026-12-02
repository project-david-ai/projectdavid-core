"""Execution primitives without downloading models or contacting services."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from src.api.entities_api.services.ingestion.embeddings import (
    BATCH_SIZE,
    MODEL_IDENTITY,
    MODEL_NAME,
    MODEL_REVISION,
    VECTOR_SIZE,
    EmbeddingRuntime,
)
from src.api.entities_api.services.ingestion.execution import execute_claim
from src.api.entities_api.services.ingestion.processor import Chunk, iter_chunks
from src.api.entities_api.services.ingestion.vector_writer import build_points

IDENTITY = MODEL_IDENTITY


class Model:
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text) + [0, 0])

    def get_sentence_embedding_dimension(self):
        return VECTOR_SIZE

    def get_max_seq_length(self):
        return 18

    def encode(self, texts, **kwargs):
        assert kwargs["normalize_embeddings"] is True
        return [[1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts]


def runtime():
    def loader(name, **kwargs):
        assert name == MODEL_NAME
        assert kwargs["revision"] == MODEL_REVISION
        assert kwargs["device"] == "cpu"
        assert kwargs["trust_remote_code"] is False
        return Model()

    return EmbeddingRuntime(IDENTITY, model_loader=loader)


def claim(generation="first"):
    return SimpleNamespace(
        association_id="vsf_test",
        generation=generation,
        source_file_id="file_test",
        filename="report.txt",
        embedding_model=IDENTITY,
        collection_name="test",
    )


def test_embedding_runtime_pins_revision_and_rejects_truncation():
    model = runtime()
    assert model.fits("x" * 16)
    assert not model.fits("x" * 17)
    assert len(model.encode(["hello"])[0]) == VECTOR_SIZE
    with pytest.raises(ValueError):
        model.encode(["x" * 17])
    with pytest.raises(ValueError):
        EmbeddingRuntime(MODEL_NAME + "@main")


def test_text_chunks_preserve_long_input(tmp_path):
    path = tmp_path / "report.txt"
    content = "0123456789" * 1000
    path.write_text(content, encoding="utf-8")
    chunks = list(iter_chunks(path, runtime().fits))
    assert "".join(chunk.text for chunk in chunks) == content
    assert all(len(chunk.text) <= 16 for chunk in chunks)


def test_pdf_citations_follow_sorted_source_lines(tmp_path, monkeypatch):
    import pdfplumber

    path = tmp_path / "report.pdf"
    path.write_bytes(b"fixture")
    closed = []
    page = SimpleNamespace(
        extract_text_lines=lambda: [
            {"top": 20, "text": "second"},
            {"top": 5, "text": "first"},
            {"top": 10, "text": ""},
        ],
        close=lambda: closed.append(True),
    )

    @contextmanager
    def open_pdf(_):
        yield SimpleNamespace(pages=[page])

    monkeypatch.setattr(pdfplumber, "open", open_pdf)
    chunks = list(iter_chunks(path, runtime().fits))
    assert chunks == [Chunk("first\nsecond", {"page": 1, "lines": [1, 3]})]
    assert closed == [True]


def test_generation_point_ids_and_reserved_metadata():
    chunks = [Chunk("text", {"file_id": "forged", "page": 2, "lines": [4]})]
    vectors = runtime().encode(["text"])
    first = build_points(claim(), 7, chunks, vectors)
    assert first == build_points(claim(), 7, chunks, vectors)
    assert first[0]["id"] != build_points(claim("second"), 7, chunks, vectors)[0]["id"]
    assert first[0]["payload"]["file_id"] == "vsf_test"
    assert first[0]["payload"]["chunk_index"] == 7
    assert first[0]["payload"]["lines"] == [4]
    with pytest.raises(ValueError):
        build_points(claim(), 0, chunks, [[float("nan")] * VECTOR_SIZE])


def test_execute_batches_fenced_and_removes_temporary_bytes():
    paths = []
    points = []
    sizes = []
    active = False
    completed = []

    class Lifecycle:
        def heartbeat(self, current):
            assert current.association_id == "vsf_test"

        @contextmanager
        def fence(self, current):
            nonlocal active
            assert not active
            active = True
            try:
                yield
            finally:
                active = False

        def complete(self, current, expected, verify):
            assert not paths[0].exists()
            assert verify(current) == expected
            completed.append(expected)

    class Writer:
        def write(self, current, start, chunks, vectors):
            assert active
            sizes.append(len(chunks))
            points.extend(build_points(current, start, chunks, vectors))

        def count(self, current):
            return len(points)

    def download(lifecycle, current, destination):
        paths.append(destination)
        destination.write_text("x" * 1200, encoding="utf-8")

    count = execute_claim(
        Lifecycle(), claim(), runtime(), Writer(), downloader=download
    )
    assert count > 32
    assert all(0 < size <= BATCH_SIZE for size in sizes)
    assert [point["payload"]["chunk_index"] for point in points] == list(range(count))
    assert completed == [count]


def test_empty_document_is_not_published(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="no extractable text"):
        list(iter_chunks(path, runtime().fits))


def test_failed_write_cleans_source_without_completing():
    paths = []

    class Lifecycle:
        def heartbeat(self, current):
            pass

        @contextmanager
        def fence(self, current):
            yield

        def complete(self, *args):
            pytest.fail("Failed ingestion must not complete")

    class Writer:
        def write(self, *args):
            raise RuntimeError("unconfirmed write")

    def download(lifecycle, current, destination):
        paths.append(destination)
        destination.write_text("hello", encoding="utf-8")

    with pytest.raises(RuntimeError, match="unconfirmed write"):
        execute_claim(Lifecycle(), claim(), runtime(), Writer(), downloader=download)
    assert not paths[0].exists()


def test_csv_without_description_retains_content(tmp_path):
    path = tmp_path / "report.csv"
    path.write_text("name,value\ncell,42\n", encoding="utf-8")
    chunks = list(iter_chunks(path, lambda text: True))
    assert len(chunks) == 1
    assert '"value": "42"' in chunks[0].text
    assert chunks[0].metadata == {"csv_row": 2}
