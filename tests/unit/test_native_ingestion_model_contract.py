"""Harrier contract regression tests; no model download or network access."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.entities_api.services.ingestion.embeddings import (
    BATCH_SIZE,
    MODEL_IDENTITY,
    MODEL_NAME,
    MODEL_REVISION,
    QUERY_PREFIX,
    VECTOR_SIZE,
    EmbeddingRuntime,
)


@pytest.fixture
def runtime():
    model = Mock()
    model.tokenizer = SimpleNamespace(encode=lambda text, **_: list(text))
    model.get_max_seq_length.return_value = 256
    model.get_sentence_embedding_dimension.return_value = VECTOR_SIZE
    model.encode.side_effect = lambda texts, **_: [
        [1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts
    ]
    loader = Mock(return_value=model)
    return EmbeddingRuntime(MODEL_IDENTITY, model_loader=loader), loader, model


def test_exact_qualified_model_identity(runtime):
    encoder, loader, _ = runtime
    loader.assert_not_called()
    encoder.encode(["document"])
    loader.assert_called_once_with(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu",
        trust_remote_code=False,
        model_kwargs={"torch_dtype": "float32", "use_safetensors": True},
    )
    for wrong in (
        MODEL_NAME + "@main",
        MODEL_NAME + "@" + "a" * 40,
        "sentence-transformers/paraphrase-MiniLM-L6-v2@" + "a" * 40,
    ):
        with pytest.raises(ValueError):
            EmbeddingRuntime(wrong)


def test_passage_and_query_prompts_match_benchmark(runtime):
    encoder, loader, model = runtime
    encoder.encode(["document"])
    assert model.encode.call_args.args == (["document"],)
    assert model.encode.call_args.kwargs["prompt"] == ""
    assert model.encode.call_args.kwargs["normalize_embeddings"] is True
    assert len(encoder.encode_query("question")) == 1024
    assert QUERY_PREFIX == (
        "Instruct: Given a question, retrieve passages that contain evidence "
        "answering the question.\nQuery: "
    )
    assert model.encode.call_args.args == ([QUERY_PREFIX + "question"],)
    assert model.encode.call_args.kwargs["prompt"] == ""
    assert model.encode.call_args.kwargs["batch_size"] == 1
    assert loader.call_count == 1


def test_query_token_budget_includes_instruction(runtime):
    encoder, _, model = runtime
    text = "x" * 256
    assert encoder.fits(text)
    assert not encoder.fits_query(text)
    with pytest.raises(ValueError):
        encoder.encode_query(text)
    with pytest.raises(ValueError):
        encoder.encode_query("   ")
    model.encode.assert_not_called()


def test_document_batch_is_bounded(runtime):
    encoder, _, model = runtime
    assert len(encoder.encode(["passage"] * BATCH_SIZE)) == BATCH_SIZE == 4
    assert model.encode.call_args.kwargs["batch_size"] == BATCH_SIZE
    with pytest.raises(ValueError):
        encoder.encode(["passage"] * (BATCH_SIZE + 1))


@pytest.mark.parametrize("invalid", [[1.0] * 384, [0.0] * 1024, [float("nan")] * 1024])
def test_rejects_invalid_model_output(runtime, invalid):
    encoder, _, model = runtime
    model.encode.side_effect = None
    model.encode.return_value = [invalid]
    with pytest.raises(ValueError, match="Invalid normalized model output"):
        encoder.encode(["passage"])
