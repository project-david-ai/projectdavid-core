from functools import lru_cache
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as FastApiPath
from fastapi import Query, status
from projectdavid_common import UtilsInterface, ValidationInterface
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.entities_api.dependencies import get_api_key, get_db
from src.api.entities_api.models.models import ApiKey as ApiKeyModel
from src.api.entities_api.models.models import VectorStore, VectorStoreFile
from src.api.entities_api.services.erasure_state import require_mutable_user
from src.api.entities_api.services.ingestion.association_reconciliation import (
    detach_association,
    lock_active_store,
)
from src.api.entities_api.services.ingestion.lifecycle import (
    IngestionConflict,
    Status,
    StoreStatus,
)
from src.api.entities_api.services.ingestion.native_api import (
    AttachmentRead,
    NativeAttachmentCreate,
    RawAttachmentCreate,
    StoreCreate,
    StoreRead,
    admit_attachment,
    read_attachments,
    validate_embedding_model,
)
from src.api.entities_api.services.ingestion.store_deletion import (
    begin_store_deletion,
    finish_store_deletion,
    new_collection_name,
    validate_store_config,
)
from src.api.entities_api.services.ingestion.text_search import (
    TextSearch,
    query_text_store,
)
from src.api.entities_api.services.ingestion.visibility import query_visible_store
from src.api.entities_api.services.vector_runtime.base_vector_store import (
    StoreExistsError,
)
from src.api.entities_api.services.vector_runtime.schemas import (
    VectorHit,
    VectorSearch,
    VectorUpsert,
    VectorUpsertResult,
)
from src.api.entities_api.services.vector_runtime.vector_store_manager import (
    VectorStoreManager,
)
from src.api.entities_api.services.vectors_service import (
    DatabaseConflictError,
    VectorStoreDBError,
    VectorStoreDBService,
    VectorStoreFileNotFoundError,
)
from src.api.entities_api.utilities.check_admin_status import _is_admin

router = APIRouter()
log = UtilsInterface.LoggingUtility()


@lru_cache(maxsize=1)
def get_vector_runtime():
    return VectorStoreManager()


def _storage_call(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except HTTPException:
        raise
    except IngestionConflict as exc:
        raise HTTPException(status_code=404, detail="Vector store not found.") from exc
    except StoreExistsError as exc:
        raise HTTPException(
            status_code=409, detail="Vector store already exists."
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail="Invalid vector configuration or dimensions."
        ) from exc
    except Exception as exc:
        log.error("Vector storage operation failed: %s", exc)
        raise HTTPException(
            status_code=503, detail="Vector storage unavailable."
        ) from exc


def _require_store_access(
    store_id: str, db: Session, auth_key: ApiKeyModel, service: VectorStoreDBService
):
    store = service.get_vector_store_by_id(store_id)
    if not store or (
        store.user_id != auth_key.user_id and not _is_admin(auth_key.user_id, db)
    ):
        raise HTTPException(status_code=404, detail="Vector store not found.")
    if store.status == ValidationInterface.StatusEnum.deleted:
        raise HTTPException(status_code=404, detail="Vector store not found.")
    return store


def _lock_store_for_write(db, store, store_id):
    locked = _storage_call(lock_active_store, db, store.user_id, store_id)
    if locked.collection_name != store.collection_name:
        raise HTTPException(status_code=404, detail="Vector store not found.")
    return locked


# ── Vector Store CRUD ─────────────────────────────────────────────────────────


@router.post(
    "/vector-stores",
    response_model=StoreRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create Vector Store",
    description=(
        "Creates a new vector-store.\n\n"
        "- **Regular callers** → the store is assigned to *their* user-id.\n"
        "- **Admins** → may pass the optional `owner_id` query-param to create "
        "the store for a different user."
    ),
)
def create_vector_store(
    data: StoreCreate,
    owner_id: str | None = Query(
        default=None,
        description="Target user-id (admin-only). If omitted, the store is created for the caller.",
    ),
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    if owner_id is None:
        owner_id = auth_key.user_id
    elif owner_id != auth_key.user_id and not _is_admin(auth_key.user_id, db):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins may specify owner_id.",
        )

    log.info(
        "Create vector-store %s  owner=%s  requested_by=%s",
        data.shared_id,
        owner_id,
        auth_key.user_id,
    )
    require_mutable_user(db, owner_id)
    _storage_call(validate_store_config, data.config)
    embedding_model = getattr(data, "embedding_model", None)
    _storage_call(
        validate_embedding_model,
        embedding_model,
        data.vector_size,
        data.distance_metric,
    )
    service = VectorStoreDBService(db)
    if service.get_vector_store_by_id(data.shared_id) is not None:
        raise HTTPException(status_code=409, detail="Vector store already exists.")
    runtime = get_vector_runtime()
    collection_name = new_collection_name()
    log.info("Allocating collection %s for store %s", collection_name, data.shared_id)
    _storage_call(
        runtime.create_store,
        store_name=collection_name,
        vector_size=data.vector_size,
        distance=data.distance_metric,
    )
    try:
        return service.create_vector_store(
            shared_id=data.shared_id,
            name=data.name,
            user_id=owner_id,
            vector_size=data.vector_size,
            distance_metric=data.distance_metric,
            config=data.config,
            collection_name=collection_name,
            embedding_model=embedding_model,
        )
    except Exception as exc:
        # Only a definite uniqueness conflict proves that our new physical
        # collection cannot be referenced by a committed store. An ambiguous
        # commit must not be compensated by deleting possibly live data.
        if isinstance(exc, DatabaseConflictError):
            try:
                runtime.delete_store(collection_name)
            except Exception:
                log.exception("Failed to compensate vector collection creation")
            raise HTTPException(
                status_code=409, detail="Vector store already exists."
            ) from exc
        log.error(
            "Collection metadata creation unconfirmed | collection=%s", collection_name
        )
        raise HTTPException(
            status_code=500, detail="Vector store metadata creation failed."
        ) from exc


@router.get(
    "/vector-stores",
    response_model=List[StoreRead],
    summary="List current user's Vector Stores",
)
def list_my_vector_stores(
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    service = VectorStoreDBService(db)
    return service.get_stores_by_user(auth_key.user_id)


@router.get(
    "/vector-stores/admin/by-user",
    response_model=List[StoreRead],
    summary="(Admin) List vector-stores for a given user",
)
def list_vector_stores_by_user(
    owner_id: str = Query(..., description="Target user-id"),
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    if not _is_admin(auth_key.user_id, db):
        raise HTTPException(status_code=403, detail="Admin privilege required.")
    service = VectorStoreDBService(db)
    return service.get_stores_by_user(owner_id)


@router.get(
    "/vector-stores/lookup/collection",
    response_model=StoreRead,
    summary="Get Vector Store by Collection Name",
    description="Retrieves vector-store metadata using its unique collection name.",
)
def get_vector_store_by_collection(
    name: str = Query(..., description="Collection name to look up"),
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    service = VectorStoreDBService(db)
    store = service.get_vector_store_by_collection_name(name)
    if not store or (
        store.user_id != auth_key.user_id and not _is_admin(auth_key.user_id, db)
    ):
        raise HTTPException(status_code=404, detail="Collection not found.")
    if store.status == ValidationInterface.StatusEnum.deleted:
        raise HTTPException(status_code=404, detail="Vector store not found.")
    return store


@router.get(
    "/vector-stores/{vector_store_id}",
    response_model=StoreRead,
)
def get_vector_store(
    vector_store_id: str = FastApiPath(...),
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    service = VectorStoreDBService(db)
    store = service.get_vector_store_by_id(vector_store_id)
    if not store or (
        store.user_id != auth_key.user_id and not _is_admin(auth_key.user_id, db)
    ):
        raise HTTPException(status_code=404, detail="Vector store not found.")
    if store.status == ValidationInterface.StatusEnum.deleted:
        raise HTTPException(status_code=404, detail="Vector store not found.")
    return store


@router.delete(
    "/vector-stores/{vector_store_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete Vector Store",
    description=(
        "Deletes a vector store.\n\n"
        "- **Soft-delete** (default, `permanent=false`) → stamps `deleted_at` and sets "
        "`status=deleted`. The DB record and Qdrant collection are preserved and can be "
        "restored. The store becomes invisible to all normal read/write paths immediately.\n\n"
        "- **Hard-delete** (`permanent=true`) → permanently destroys the DB record and the "
        "backing Qdrant collection. Irreversible deletion intent is committed before "
        "collection cleanup; failed cleanup is retried against the hidden store."
    ),
)
def delete_vector_store(
    vector_store_id: str = FastApiPath(...),
    permanent: bool = Query(
        False,
        description="Set true to permanently destroy the DB record and Qdrant collection.",
    ),
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    log.info(
        "User '%s' – delete store %s permanent=%s",
        auth_key.user_id,
        vector_store_id,
        permanent,
    )
    service = VectorStoreDBService(db)
    store = service.get_vector_store_by_id(vector_store_id)
    if not store or (
        store.user_id != auth_key.user_id and not _is_admin(auth_key.user_id, db)
    ):
        raise HTTPException(status_code=404, detail="Vector store not found.")

    def remove_collection(name):
        result = get_vector_runtime().delete_store(name)
        return result.get("status") in {"deleted", "absent"}

    try:
        started = _storage_call(
            begin_store_deletion,
            db,
            store.user_id,
            vector_store_id,
            store.collection_name,
            permanent=permanent,
        )
        if not started:
            raise HTTPException(status_code=404, detail="Vector store not found.")
        # Irreversible intent is durable BEFORE any external delete request.
        db.commit()
        if permanent:
            _storage_call(
                finish_store_deletion,
                db,
                store.user_id,
                vector_store_id,
                store.collection_name,
                remove_collection=remove_collection,
            )
            db.commit()
    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        log.error("Vector store metadata deletion failed: %s", exc)
        raise HTTPException(
            status_code=503, detail="Vector store deletion could not be confirmed."
        ) from exc


# ── Vector Store Files ────────────────────────────────────────────────────────


@router.post(
    "/vector-stores/{vector_store_id}/files",
    response_model=AttachmentRead,
    status_code=status.HTTP_201_CREATED,
)
def add_file(
    file_data: NativeAttachmentCreate | RawAttachmentCreate,
    vector_store_id: str = FastApiPath(...),
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    service = VectorStoreDBService(db)
    store = _require_store_access(vector_store_id, db, auth_key, service)
    if isinstance(file_data, NativeAttachmentCreate):
        try:
            result = _storage_call(
                admit_attachment,
                db,
                store.user_id,
                vector_store_id,
                file_data.source_file_id,
                collection_name=store.collection_name,
            )
            db.commit()
            return result
        except Exception:
            db.rollback()
            raise
    locked = _lock_store_for_write(db, store, vector_store_id)
    if getattr(locked, "embedding_model", None) is not None:
        raise HTTPException(
            status_code=409, detail="Native stores require uploaded source attachments."
        )
    return service.create_vector_store_file(
        vector_store_id=vector_store_id,
        file_id=file_data.file_id,
        file_name=file_data.file_name,
        file_path=file_data.file_path,
        status=file_data.status or ValidationInterface.StatusEnum.completed,
        meta_data=file_data.meta_data,
    )


@router.get(
    "/vector-stores/{vector_store_id}/files",
    response_model=List[AttachmentRead],
)
def list_files(
    vector_store_id: str = FastApiPath(...),
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    service = VectorStoreDBService(db)
    store = _require_store_access(vector_store_id, db, auth_key, service)
    return _storage_call(
        read_attachments,
        db,
        store.user_id,
        vector_store_id,
        collection_name=store.collection_name,
    )


@router.get(
    "/vector-stores/{vector_store_id}/files/{file_id}", response_model=AttachmentRead
)
def get_file(
    vector_store_id: str,
    file_id: str,
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    store = _require_store_access(
        vector_store_id, db, auth_key, VectorStoreDBService(db)
    )
    return _storage_call(
        read_attachments,
        db,
        store.user_id,
        vector_store_id,
        association_id=file_id,
        collection_name=store.collection_name,
    )


@router.delete(
    "/vector-stores/{vector_store_id}/files",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_file(
    vector_store_id: str = FastApiPath(...),
    file_path: str = Query(...),
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    service = VectorStoreDBService(db)
    store = _require_store_access(vector_store_id, db, auth_key, service)
    # The path endpoint addresses unmanaged vectors only. A managed document
    # must be detached by its association ID, never by a payload path.
    locked_store = _lock_store_for_write(db, store, vector_store_id)
    _storage_call(
        get_vector_runtime().delete_file_from_store,
        locked_store.collection_name,
        file_path,
    )
    try:
        service.delete_vector_store_file_by_path(vector_store_id, file_path)
    except VectorStoreFileNotFoundError:
        return
    except VectorStoreDBError as exc:
        raise HTTPException(
            status_code=500, detail="File metadata deletion failed."
        ) from exc


@router.delete(
    "/vector-stores/{vector_store_id}/files/{file_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def detach_native_file(
    vector_store_id: str,
    file_id: str,
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    """Hide a managed attachment; retain its source and cleanup locator."""
    store = _require_store_access(
        vector_store_id, db, auth_key, VectorStoreDBService(db)
    )
    detached = _storage_call(
        detach_association, db, store.user_id, vector_store_id, file_id
    )
    if not detached:
        raise HTTPException(status_code=404, detail="Vector store file not found.")
    db.commit()


@router.patch(
    "/vector-stores/{vector_store_id}/files/{file_id}",
    response_model=ValidationInterface.VectorStoreFileRead,
)
def update_file_status(
    file_status: ValidationInterface.VectorStoreFileUpdateStatus,
    vector_store_id: str = FastApiPath(...),
    file_id: str = FastApiPath(...),
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    service = VectorStoreDBService(db)
    store = _require_store_access(vector_store_id, db, auth_key, service)
    # Serialize the legacy status mutation with native ingestion admission and
    # claims. Native association status belongs exclusively to the lifecycle.
    require_mutable_user(db, store.user_id)
    locked_store = db.execute(
        select(VectorStore)
        .where(
            VectorStore.id == vector_store_id,
            VectorStore.user_id == store.user_id,
        )
        .with_for_update()
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()
    if (
        locked_store is None
        or locked_store.deleted_at is not None
        or locked_store.status == StoreStatus.deleted
    ):
        raise HTTPException(status_code=404, detail="Vector store not found.")
    row = db.execute(
        select(VectorStoreFile)
        .where(
            VectorStoreFile.id == file_id,
            VectorStoreFile.vector_store_id == vector_store_id,
        )
        .with_for_update()
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()
    if row is None or row.status == Status.deleted:
        raise HTTPException(status_code=404, detail="Vector store file not found.")
    if row.source_file_id is not None:
        raise HTTPException(
            status_code=409, detail="Native ingestion status is platform-managed."
        )
    return service.update_vector_store_file_status(
        file_id, file_status.status, file_status.error_message
    )


@router.post(
    "/vector-stores/{vector_store_id}/vectors", response_model=VectorUpsertResult
)
def upsert_vectors(
    data: VectorUpsert,
    vector_store_id: str,
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    service = VectorStoreDBService(db)
    store = _require_store_access(vector_store_id, db, auth_key, service)
    store = _lock_store_for_write(db, store, vector_store_id)
    if getattr(store, "embedding_model", None) is not None:
        raise HTTPException(
            status_code=409, detail="Native stores do not accept raw vector writes."
        )
    if any(len(v) != store.vector_size for v in data.vectors):
        raise HTTPException(
            status_code=422, detail="Vector dimensions do not match store."
        )
    metadata = data.metadata
    if data.file:
        # File identity is server-enforced so vector deletion matches the DB record.
        metadata = [
            {
                **md,
                "file_id": data.file.file_id,
                "file_path": data.file.file_path,
                "file_name": data.file.file_name,
            }
            for md in metadata
        ]
    runtime = get_vector_runtime()
    result = _storage_call(
        runtime.add_to_store,
        store.collection_name,
        data.texts,
        data.vectors,
        metadata,
        vector_name=data.vector_name,
    )
    record = None
    if data.file:
        try:
            record = service.create_vector_store_file(
                vector_store_id=vector_store_id,
                **data.file.model_dump(exclude={"status"}),
                status=data.file.status or ValidationInterface.StatusEnum.completed,
            )
        except Exception as exc:
            try:
                runtime.delete_points(store.collection_name, result["point_ids"])
            except Exception:
                log.exception("Failed to compensate file vector insertion")
            raise HTTPException(
                status_code=500, detail="File metadata creation failed."
            ) from exc
    if not data.file:
        db.commit()
    return VectorUpsertResult(
        status="success", points_inserted=result["points_inserted"], file=record
    )


@router.post("/vector-stores/{vector_store_id}/search", response_model=list[VectorHit])
def search_vectors(
    data: VectorSearch | TextSearch,
    vector_store_id: str,
    db: Session = Depends(get_db),
    auth_key: ApiKeyModel = Depends(get_api_key),
):
    service = VectorStoreDBService(db)
    store = _require_store_access(vector_store_id, db, auth_key, service)
    if isinstance(data, TextSearch):
        owner_id, collection_name = store.user_id, store.collection_name
        # Read-only HTTP authorization transaction: release the snapshot before
        # calling the encoder, which independently acquires the tenant lock.
        db.rollback()
        hits = _storage_call(
            query_text_store,
            get_vector_runtime(),
            owner_id=owner_id,
            store_id=vector_store_id,
            data=data,
            expected_collection=collection_name,
        )
    else:
        if len(data.query_vector) != store.vector_size:
            raise HTTPException(
                status_code=422, detail="Query dimensions do not match store."
            )
        hits = _storage_call(
            query_visible_store,
            get_vector_runtime(),
            owner_id=store.user_id,
            store_id=vector_store_id,
            **data.model_dump(),
        )
    return [
        {
            **hit,
            "vector_id": hit["id"],
            "meta_data": hit["metadata"],
            "store_id": vector_store_id,
        }
        for hit in hits
    ]
