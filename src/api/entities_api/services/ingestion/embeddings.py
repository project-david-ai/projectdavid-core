"""CPU model runtime shared by ingestion and future text-query transport."""

import math
import re
from threading import Lock

MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
VECTOR_SIZE = 384
BATCH_SIZE = 32


class EmbeddingRuntime:
    def __init__(self, identity, *, model_loader=None):
        name, separator, revision = identity.partition("@")
        if (
            name != MODEL_NAME
            or not separator
            or not re.fullmatch(r"[0-9a-f]{40}", revision)
        ):
            raise ValueError(
                "Expected the supported model with an exact commit revision."
            )
        self.identity = identity
        self.revision = revision
        self._loader = model_loader
        self._model = None
        self._lock = Lock()

    def _load(self):
        if self._model is None:
            loader = self._loader
            if loader is None:
                from sentence_transformers import SentenceTransformer

                loader = SentenceTransformer
            model = loader(
                MODEL_NAME,
                revision=self.revision,
                device="cpu",
                trust_remote_code=False,
            )
            if model.get_sentence_embedding_dimension() != VECTOR_SIZE:
                raise ValueError("Unexpected embedding dimensions.")
            if not model.get_max_seq_length():
                raise ValueError("Embedding model has no sequence limit.")
            self._model = model
        return self._model

    def fits(self, text):
        with self._lock:
            model = self._load()
            return (
                len(
                    model.tokenizer.encode(
                        text, add_special_tokens=True, truncation=False
                    )
                )
                <= model.get_max_seq_length()
            )

    def encode(self, texts):
        if not 1 <= len(texts) <= BATCH_SIZE:
            raise ValueError("Invalid embedding batch size.")
        with self._lock:
            model = self._load()
            for text in texts:
                if (
                    not text.strip()
                    or len(
                        model.tokenizer.encode(
                            text, add_special_tokens=True, truncation=False
                        )
                    )
                    > model.get_max_seq_length()
                ):
                    raise ValueError("Empty or oversized embedding input.")
            values = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = [[float(value) for value in vector] for vector in values]
            if len(vectors) != len(texts) or any(
                len(v) != VECTOR_SIZE or not all(math.isfinite(x) for x in v)
                for v in vectors
            ):
                raise ValueError("Invalid model output.")
            return vectors
