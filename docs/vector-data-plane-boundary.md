# Vector data-plane boundary

## Current architecture: native ingestion

Core owns authenticated vector-store operations, tenant isolation and lifecycle metadata. Its dedicated ingestion worker owns document processing and embedding compute. Qdrant remains internal to the platform. The SDK is an authenticated HTTP client and does not depend on local embedding or document-processing libraries.

This supersedes the earlier client-side embedding architecture. The unmanaged numerical-vector API remains a separate compatibility path; native stores use server-managed ingestion and text search.

## Gateway and dependency ownership

Consumers use the Core API base URL and API key through the existing gateway. No public Qdrant port or dedicated Qdrant gateway route is required. The worker query endpoint is internal to the deployment.

- API container: `api_unhashed_reqs.txt` and `api_reqs_hashed.txt`.
- Native ingestion container: `ingestion_requirements.in` and `ingestion_reqs_hashed.txt`.
- SDK: `projectdavid>=1.122.0`, without local embedding extras.

The ingestion worker explicitly declares its embedding, document-processing and vector-storage dependencies. Native ingestion does not rely on an SDK FileProcessor or a consumer's local ML environment.

## Native API contract

| Operation | Endpoint | Contract |
|---|---|---|
| Create store | `POST /v1/vector-stores` | Native embedding model, compatible dimensions and distance metric |
| Upload source | `POST /v1/uploads` | Multipart file with purpose `assistants` |
| Attach source | `POST /v1/vector-stores/{id}/files` | `source_file_id`; server-managed asynchronous ingestion |
| List attachments | `GET /v1/vector-stores/{id}/files` | Attachment IDs, source IDs, status and ingestion metadata |
| Read attachment | `GET /v1/vector-stores/{id}/files/{association_id}` | Poll ingestion state |
| Search | `POST /v1/vector-stores/{id}/search` | `query_text`, optional `top_k`, `filters`, `score_threshold`, `offset` |
| Detach source | `DELETE /v1/vector-stores/{id}/files/{association_id}` | Remove association/indexed content; retain original source |
| Delete store | `DELETE /v1/vector-stores/{id}` | Soft delete by default; `permanent=true` for hard deletion |

Native search accepts query text (1–4096 characters) with top-k 1–100 and offset 0–10000. Native search does not accept caller-supplied query vectors; native stores reject raw vector upserts. Search results include passage text, score, identifiers and source metadata.

## Tenancy and lifecycle

Core authenticates resource operations and validates ownership of stores and source files. Native attachment admission is server-managed and coordinates with account erasure state. Attachment identity is distinct from source-file identity. Clients observe ingestion state rather than mutating it.

Native provenance includes source-file identity, file name, chunk index and available parser-generated page/line metadata. A chunk's line range is not automatically a field-level citation.

## Legacy compatibility

Unmanaged stores retain the numerical-vector operations needed by existing integrations. Do not submit unmanaged raw vectors to native stores or change an existing store's dimensions/model as a substitute for reindexing. Legacy store migration is a separate operation.

## Validation and release acceptance

Verify API and SDK store creation, source upload and attachment, completion polling, text search, and source provenance against a deployed native ingestion worker. Verify tenant isolation, detachment, soft/hard deletion and erasure separately. For multi-turn file search, validate orchestration completion and response latency independently of retrieval success.

Earlier client-side embedding acceptance results do not establish native ingestion or account-erasure acceptance.
