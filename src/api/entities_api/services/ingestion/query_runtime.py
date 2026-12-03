"""Private, bounded query encoder. Run independently of document execution.

No published host port. The deployment must provide a private network and
an explicit shared token. A transport timeout does not cancel worker activity.
"""

import hmac
import logging
import os
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from .activity import acknowledge_activity, register_activity
from .embeddings import EmbeddingRuntime
from .query_client import (
    MAX_QUERY_BYTES,
    QUERY_PATH,
    QueryRequest,
    QueryResponse,
    validate_token,
)

logger = logging.getLogger(__name__)


class QueryEncoder:
    def __init__(self, sessions, runtime, *, worker_id=None):
        self.sessions = sessions
        self.runtime = runtime
        self.worker_id = worker_id or uuid4().hex
        self._busy = Lock()

    def _encode(self, text):
        # The model is CPU-only and synchronous. Ordinary Exceptions mean the
        # local call returned; BaseException/process interruption is not drain.
        try:
            if not self.runtime.fits_query(text):
                return None, 422
            vector = self.runtime.encode_query(text)
            return (
                QueryResponse(embedding_model=self.runtime.identity, vector=vector),
                None,
            )
        except Exception as error:
            logger.warning("Native query encoding failed (%s).", type(error).__name__)
            return None, 503

    def encode(self, request):
        if request.embedding_model != self.runtime.identity:
            raise HTTPException(status_code=503, detail="Embedding model unavailable.")
        if not request.text.strip():
            raise HTTPException(status_code=422, detail="Invalid query text.")
        if not self._busy.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="Native query service busy.")
        try:
            try:
                activity = register_activity(
                    self.sessions,
                    user_id=request.user_id,
                    worker_id=self.worker_id,
                    kind="query",
                )
            except HTTPException:
                raise
            except Exception as error:
                logger.warning(
                    "Native query admission failed (%s).", type(error).__name__
                )
                raise HTTPException(
                    status_code=503, detail="Native query service unavailable."
                ) from None
            result, failure = self._encode(request.text)
            # Only reached after synchronous execution returned. A disconnected
            # caller does not bypass this; process interruption retains the row.
            try:
                acknowledge_activity(self.sessions, activity)
            except Exception as error:
                logger.warning(
                    "Native query acknowledgement failed (%s).", type(error).__name__
                )
                raise HTTPException(
                    status_code=503, detail="Native query service unavailable."
                ) from None
            if failure is not None:
                raise HTTPException(
                    status_code=failure, detail="Native query encoding failed."
                )
            return result
        finally:
            self._busy.release()


def create_query_app(encoder, token):
    expected = ("Bearer " + validate_token(token)).encode("ascii")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.post(QUERY_PATH, response_model=QueryResponse)
    async def query(request: Request):
        supplied = request.headers.get("authorization", "").encode("utf-8")
        if not hmac.compare_digest(supplied, expected):
            raise HTTPException(status_code=401, detail="Unauthorized.")
        body = bytearray()
        try:
            async for part in request.stream():
                body.extend(part)
                if len(body) > MAX_QUERY_BYTES:
                    raise HTTPException(
                        status_code=413, detail="Query request too large."
                    )
            data = QueryRequest.model_validate_json(body)
        except ValidationError:
            raise HTTPException(
                status_code=422, detail="Invalid query request."
            ) from None
        except ClientDisconnect:
            raise HTTPException(
                status_code=400, detail="Incomplete query request."
            ) from None
        finally:
            body.clear()
        # The lock is acquired/released in the synchronous worker, not the
        # request coroutine, so cancellation cannot admit overlapping encoding.
        return await run_in_threadpool(encoder.encode, data)

    return app


def main():
    import uvicorn

    from src.api.entities_api.db.database import SessionLocal, wait_for_databases

    token = validate_token(os.environ.get("INGESTION_QUERY_TOKEN"))
    runtime = EmbeddingRuntime(os.environ["INGESTION_EMBEDDING_MODEL"])
    wait_for_databases()
    app = create_query_app(QueryEncoder(SessionLocal, runtime), token)
    uvicorn.run(
        app,
        host="0.0.0.0",  # nosec B104 - authenticated internal Docker service
        port=9011,
        workers=1,
        access_log=False,
        limit_concurrency=16,
    )


if __name__ == "__main__":
    main()
