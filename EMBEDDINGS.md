# Native embeddings and file search

## Purpose

Project David separates document and embedding compute from the public API and SDK. With native ingestion, the deployed platform owns both the vector compute and storage planes. The API is the authenticated tenancy boundary; a dedicated ingestion worker performs document processing and embedding computation.

The SDK is an HTTP client. It does not parse documents, generate embeddings, or connect directly to Qdrant.

## Architecture

```text
Application / Agent
        |
        | SDK / authenticated HTTP
        v
Nginx / Core API
        |
        +--> file storage and vector-store metadata
        +--> ownership and ingestion admission
        +--> native ingestion worker
        |       - document parsing and chunking
        |       - document and query embeddings
        |       - indexing and similarity search
        |
        +--> internal Qdrant (vector storage and lifecycle)
```

The native ingestion worker owns its ML and document-processing dependencies in `ingestion_requirements.in` and `ingestion_reqs_hashed.txt`. The SDK does not require Torch, Sentence Transformers, Qdrant, or document-processing packages. The API image has its own requirements manifests.

## Installation

```bash
pip install "projectdavid>=1.122.0"
```

No SDK embedding extra or Qdrant host configuration is required. Use the Project David API base URL and API key.

## Native vector stores

New native file-search stores use the server-selected embedding model. The native ingestion release uses `microsoft/harrier-oss-v1-0.6b@f9b9dc8d367d443f2479d27aa5d8d2850c0774ee`, with 1024-dimensional cosine vectors.

A native store's embedding model and vector dimensions must remain consistent with its indexed content. Existing unmanaged stores are not converted by changing their metadata; migration requires reindexing source documents into a compatible native store.

## File ingestion and retrieval

1. Create a native vector store through the SDK or API.
2. Upload the source document to Core's file storage.
3. Attach the source file ID to the vector store. The attachment has its own ID, distinct from the source file ID.
4. Observe the server-managed ingestion status: queued, processing, completed, or failed.
5. Search using query text. The native worker generates the query embedding with the store's compatible model.
6. Consume returned passages, scores, and available source metadata.

```python
from projectdavid import Entity

client = Entity(base_url="http://localhost:80", api_key=api_key)
vectors = client.vectors
store = vectors.create_vector_store("documents")
attachment = vectors.add_file_to_vector_store(store.id, "document.pdf")
completed = vectors.wait_for_ingestion(store.id, attachment.id)
hits = vectors.search_vector_store(store.id, "What does the document say?")
```

The attachment status is managed by Core and its worker, not by the SDK. Native stores do not accept caller-computed vector upserts. The separate unmanaged numerical-vector API remains available for legacy integrations.

## Evidence and provenance

Retrieved passages carry source identity, file name, chunk index and, where supported by the document parser, page and line metadata. Page and line metadata describe the extracted source text, not necessarily printed page or line labels. Chunk-level ranges must not be represented as exact field-level citations unless the field offset is established.

## Deletion and network boundary

Detach a document using the attachment ID. Detaching does not delete the original uploaded source file. Store deletion and source-file deletion remain distinct operations. Qdrant and the worker's query endpoint are internal services; consumers communicate only with the authenticated Core API.

## Runtime responsibilities

| Component | Responsibility |
|---|---|
| Application / agent | Select stores, submit queries, consume evidence |
| SDK | Authenticated HTTP operations, ingestion status polling |
| Core API | Authentication, tenancy, file/store metadata, admission, lifecycle |
| Native ingestion worker | Parsing, chunking, embedding, indexing, text-query execution |
| Qdrant | Internal vector persistence and similarity search |

The retired SDK FileProcessor and local embedding extras are not part of the native SDK contract.
