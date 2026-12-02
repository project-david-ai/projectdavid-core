"""Pinned CPU embedding contract; importing this module never loads Torch."""

import math
import os
from threading import Lock

MODEL_NAME = "microsoft/harrier-oss-v1-0.6b"
MODEL_REVISION = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"
MODEL_IDENTITY = f"{MODEL_NAME}@{MODEL_REVISION}"
VECTOR_SIZE = 1024
BATCH_SIZE = 4
QUERY_PREFIX = (
    "Instruct: Given a question, retrieve passages that contain evidence "
    "answering the question.\nQuery: "
)


class EmbeddingRuntime:
    def __init__(self, identity, *, model_loader=None):
        if identity != MODEL_IDENTITY:
            raise ValueError("Expected the qualified embedding model and revision.")
        self.identity = identity
        self.revision = MODEL_REVISION
        self._loader = model_loader
        self._model = None
        self._lock = Lock()

    def _load(self):
        if self._model is None:
            loader = self._loader
            if loader is None:
                import torch
                from sentence_transformers import SentenceTransformer

                threads = int(os.environ.get("INGESTION_CPU_THREADS", "4"))
                if not 1 <= threads <= 32:
                    raise ValueError("Invalid embedding CPU thread count.")
                torch.set_num_threads(threads)
                loader = SentenceTransformer
            model = loader(
                MODEL_NAME,
                revision=self.revision,
                device="cpu",
                trust_remote_code=False,
                model_kwargs={"torch_dtype": "float32", "use_safetensors": True},
            )
            if model.get_sentence_embedding_dimension() != VECTOR_SIZE:
                raise ValueError("Unexpected embedding dimensions.")
            if not model.get_max_seq_length():
                raise ValueError("Embedding model has no sequence limit.")
            self._model = model
        return self._model

    @staticmethod
    def _fits(model, text):
        return (
            bool(text.strip())
            and len(
                model.tokenizer.encode(text, add_special_tokens=True, truncation=False)
            )
            <= model.get_max_seq_length()
        )

    def fits(self, text):
        with self._lock:
            return self._fits(self._load(), text)

    def fits_query(self, text):
        return bool(text.strip()) and self.fits(QUERY_PREFIX + text)

    def encode_query(self, text):
        if not text.strip():
            raise ValueError("Empty embedding query.")
        return self.encode([QUERY_PREFIX + text])[0]

    def encode(self, texts):
        if not 1 <= len(texts) <= BATCH_SIZE:
            raise ValueError("Invalid embedding batch size.")
        with self._lock:
            model = self._load()
            if not all(self._fits(model, text) for text in texts):
                raise ValueError("Empty or oversized embedding input.")
            values = model.encode(
                texts,
                prompt="",
                batch_size=len(texts),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = [[float(value) for value in vector] for vector in values]
            if len(vectors) != len(texts) or any(
                len(vector) != VECTOR_SIZE
                or not all(math.isfinite(x) for x in vector)
                or not math.isclose(
                    math.sqrt(sum(x * x for x in vector)),
                    1.0,
                    rel_tol=0.0,
                    abs_tol=0.005,
                )
                for vector in vectors
            ):
                raise ValueError("Invalid normalized model output.")
            return vectors
