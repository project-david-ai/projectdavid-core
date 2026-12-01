# Project David — Web multimedia worker handover

**Checkpoint:** 1 December 2026 UTC (30 November Argentina local evening).

## 1. Mission and current release gate

Extend the existing web search capability to discover, select, persist and render images and videos across supported model families. The GPT-OSS/Together path is proven locally. Do not build a separate multimedia architecture per family.

**Release is currently blocked by Core CI:** 1,035 passed, 3 failed, 4 warnings (41.66 s). The failures are:

- `tests/unit/test_research_completion_patch.py::Tests::test_normal_chat_unaffected`
- `tests/unit/test_research_completion_patch.py::Tests::test_other_provider_unchanged`
- `tests/unit/test_research_turn_patch.py::Tests::test_normal_chat_unaffected`

Each reports `AssertionError: 'failed' != 'completed'`. The underlying exception is not in the supplied CI summary. Diagnose before changing production code or fixtures. These tests exercise shared orchestration; their failure is not proof that the GPT-OSS-specific patch is at fault. Earlier versions of these tests use AST-extracted methods and fake workers; check whether current fixtures satisfy new shared media finalization/streaming contracts, but do not assume fixture failure.

Do not merge, publish images or deploy this failing revision. The wider worker-family audit can wait until the release gate is resolved.

## 2. Verified baseline

| Layer | Status |
| --- | --- |
| SearXNG image/video discovery | Live verified with Bing Images and YouTube |
| Core retrieval, selection, provenance, persistence | Live verified for GPT-OSS/Together |
| GPT-OSS native web publication guard | Live verified with protected Playground assistant |
| GPT-OSS Together Harmony stop/capture policy | Ordinary text web search and multimedia live verified |
| SDK | `projectdavid==1.121.0` published and installed in Portal runtime |
| Portal backend | 68 targeted web/research tests passed; live SSE forwarded structured media |
| Portal frontend | 19 suites, 148 tests passed; full-repository ESLint reported zero errors; existing hook warning previously observed |
| Local browser | Three images and one video preview rendered successfully |
| Link clicks, production deployment | Not yet verified |
| Other worker families | Not audited or live accepted |
| Core full CI | FAILED — see section 1 |

The successful Playground SSE run `run_WZF0twIenLE78hiH4iPJU1` on thread `thread_9fHnqUYPE1WTvqUfVccGCe` contained an initial rejected tool call followed by successful video and image searches, one final content event with exactly four valid markers, two `web_media` events (three images and one video), then `complete`. All result IDs matched the markers; no early answer content or duplicates. Separate SDK live and DB persistence tests also passed earlier. This does not establish universal model reliability.

## 3. Shared architecture and invariants

- Extend the existing `perform_web_search` tool, not a new image/video tool. Optional `content_types`: unique nonempty array of `text`, `image`, `video`; omitted means text. `count` bounds media candidates per requested category (1–6; default 3). Research retains text-only schema. Do not weaken argument validation to accommodate malformed model output.
- Discovery returns runtime-owned media IDs (`image_`/`video_` plus 64 hexadecimal digits) derived from category and target URL. Tool text contains titles, IDs and presentation markers, not arbitrary remote image URLs for the model to reproduce.
- The model selects media by standalone `[[media:ID]]` lines. Only trusted results from successful current-run Actions/tool metadata may resolve. Preserve action/call/run provenance and original URL query parameters. Do not trust a model-authored JSON object, URL or cross-run marker as a media event.
- Final answer and selected media metadata are persisted together. Shared transport emits native `web_media` events after answer content and before terminal completion. SDK sync typed events and async raw events support this contract.
- Portal backend validates/forwards the structured events. Frontend correlates with successful web calls on the active assistant message, resolves standalone markers and deduplicates. Responsive galleries and clickable video thumbnails use validated URLs; no arbitrary iframes. Ordinary Markdown/math/code/research rendering remains intact.
- Browser Playground conversation state is session-local; restoration after refresh is not implemented. Durable Core metadata is available for a future history feature, not a requirement of this worker audit.

## 4. GPT-OSS-specific lessons

The SDK test assistant had `web_access=True`; protected Playground assistant had `web_access=False` with registered native `web_search` tools. The original publication guard only checked the legacy flag, permitting speculative answer content to escape before tool execution. The fix derives native web availability from the actual extracted `perform_web_search` function, while retaining legacy activation and excluding research and engineer roles.

Together also returned Harmony parser errors inside HTTP 200 SSE responses (`Unexpected token 200012` or `200007` while expecting start token `200006`). The error persisted after publication-guard rollback; plain inference worked, but both text and multimedia web search failed. Reusing the existing Together Harmony capture and explicit stop policy for ordinary native web turns restored live text and media execution. Successful runs did not need emergency parser recovery. Do not copy Harmony handling to DeepSeek, Qwen, Llama, Gemini or unrelated providers.

Keep recovery fail-closed: existing narrow parser-error pattern, declared allowed function, stable provider ID, complete JSON object and schema validation. No guessing missing tool names, broadening recovery to side-effecting tools, or accepting incomplete calls. Provider-specific behavior remains in its appropriate adapter.

## 5. Worker-family audit (deferred)

Audit DeepSeek, Qwen, Llama, Gemini, and any other supported workers, including applicable vLLM-backed models. vLLM is a serving backend, not a model family. Inventory the actual dispatch and inheritance paths before assigning support status. Do not include retired Ollama support in this effort unless explicitly directed.

For each supported worker/provider combination:

1. **Effective tools:** verify native or legacy tool schema and matching web instructions are assembled for both `web_access=True` and registered `web_search` with the flag false. Verify research remains text-only.
2. **Tool invocation:** inspect native tool fragments or legacy call parsing, validation and shared dispatch. Test image/video categories and separate quantities; verify malformed arguments fail safely and may be retried.
3. **Publication:** verify speculative content from tool-bearing turns cannot escape; keep reasoning and tool telemetry live where supported. Publish the committed final answer exactly once. Preserve non-web live tokens and research lifecycle. Check cancellation, provider error, truncation and persistence failure. Audit whether buffering needs shared extraction rather than duplicating logic across base workers.
4. **Finalization:** verify the worker uses shared media selection/persistence and terminal streaming paths. No duplicate writes or media events; no invented IDs or cross-run reuse.
5. **Live acceptance:** run the same prompt and inspect raw SSE plus persisted assistant metadata. A visible picture alone is not evidence of a correct contract.

| Family/backend | Status | Next action |
| --- | --- | --- |
| GPT-OSS / Together | Live verified | Preserve baseline; fix CI and repeat smoke tests |
| GPT-OSS / other providers | Unverified | Audit provider flags and live path |
| DeepSeek | Unverified | Inspect base worker and provider adapters |
| Qwen | Unverified | Inspect native/legacy tool modes and publication |
| Llama | Unverified | Inspect actual worker inheritance and dispatch |
| Gemini | Unverified | Inspect actual worker inheritance and dispatch |
| vLLM-backed models | Unverified | Verify supported model/protocol combinations |

**Preferred architecture:** one shared multimedia system. If several workers require the same publication gate, consider a narrowly scoped shared OrchestratorCore/mixin mechanism after auditing them. Do not redesign working providers preemptively.

## 6. Source map and repository locations

Windows workspace: `C:\Users\franc\PycharmProjects\`.

### Core: `projectdavid-core`

Under `src/api/entities_api/`:

- `orchestration/workers/base_workers/gpt_oss_base.py` — effective native web guard, publication, Together Harmony activation.
- `orchestration/engine/orchestrator_core.py` — shared recursive tool loop and media transport integration; audit shared contracts here.
- `orchestration/mixins/context_mixin.py` — resolves platform tool registrations and instructions; research text-only schemas.
- `orchestration/mixins/web_search_mixin.py` — media discovery/dispatch and tool output.
- `orchestration/mixins/consumer_tool_handlers_mixin.py` — finalization path; confirm worker use.
- `orchestration/mixins/streaming_mixin.py` — generic provider normalization/cancellation.
- `clients/gpt_oss_wire.py` — existing Harmony capture/recovery.
- `platform_tools/definitions/web_search/perform_web_search.py` — media-capable and text-only schemas.
- `services/message_service.py`, `services/native_execution_service.py` — persistence/native execution.

Locate remaining actual paths and worker overrides with:

```powershell
git --no-pager grep -n -E 'class .*Worker|def stream\(|finalize_conversation|prepare_native_tool_context|defer_web_content|web_media' -- src/api/entities_api/orchestration
```

Relevant tests: `tests/unit/test_gpt_oss_web_turn_content.py`, `test_web_media_retrieval.py`, `test_web_media_dispatch.py`, `test_web_media_selection.py`, `test_web_media_persistence.py` under `tests/unit/`; research regression tests above. Confirm paths in repository before running if renamed.

### SDK: `entitites_sdk` (directory spelling as used locally)

`projectdavid==1.121.0`; typed `WebMediaEvent`, `WebImageResult`, `WebVideoResult`, `WebMediaResult`. No new SDK changes expected for worker audit.

### Portal backend: `projectdavid-portal-backend`

`app/playground.py` — SSE validation/forwarding; `app/core.py` — raw async inference relay. Active SDK pins updated in `requirements.txt`, `requirements.lock`, `Dockerfile.vector-worker`. Targeted tests `tests/test_playground_web_search.py` and `tests/test_deep_research.py`.

### Portal frontend: `projectdavid-portal-frontend`

`src/Playground.tsx`, `src/PlaygroundTranscript.tsx`, `src/MarkdownResponse.tsx`, `src/api.ts`, `src/webMedia.ts` and media renderer/styles/tests introduced by the frontend patch. `src/WebSearchStatus.tsx` provides successful tool-call correlation. `src/researchActivity.ts` stays separate. Verify actual diff for new renderer file names.

## 7. Acceptance prompts and evidence

Use a fresh conversation for each test; fixed provider/model and credential; Web search enabled, Deep Research disabled, other tools disabled for isolation.

```
Search the web and show me three photographs of the Golden Gate Bridge and one video about its construction.
```

Expected: session/loading, successful search statuses (recoverable validation error allowed), final content containing exactly 3 unique image markers and 1 video marker, corresponding structured records, complete. No answer before tool routing resolves. Persisted final answer and media metadata match the SSE. Browser shows gallery and video preview; verify links and thumbnail failure handling.

Controls:

- Plain chat with all tools off: `Explain the difference between TCP and UDP.` Expect ordinary streaming and completion.
- Text web search only: `Search the web for the history of the Golden Gate Bridge.` Expect sourced final answer, no required media.
- Deep Research: existing text-only behavior, citation and completion contracts, no multimedia regression.
- Deterministic regression cases: malformed schema, invented/cross-run marker, duplicate ID, cancelled run, failed save, provider error; assert no speculative/invalid media publication.

## 8. Runtime and release procedure

Local Core container `fastapi_cosmic_catalyst`; previous runtime image 1.66, hot-patched source under `/app`. Portal backend `projectdavid-portal-backend-1` uses host source bind mount `/app`. Portal nginx localhost:8081, backend localhost:8001, frontend dev server localhost:5173. Production Azure runtime previously `/home/azureuser/projectdavid-runtime`; verify current deployment versions before changing anything.

Hot-patch and verify in place first. Preserve rollback copies; compile source and compare hashes before restart. Existing Core worker backups include `/tmp/gpt_oss_base.py.pre-native-web-guard` and `/tmp/gpt_oss_base.py.native-web-guard`; verify they still exist before using. Do not overwrite unrelated local changes. Never paste credentials into diagnostic logs.

Release order after CI passes: Core commit/CI/merge and published image verification → align platform package/Compose pins with published image tags (including SearXNG template settings, without secrets) → Portal backend and frontend commits, CI and release → Azure deployment and smoke tests. SDK already published. Core latest commit/push and release state, exact new image versions, Portal commit state and production rollout are not confirmed at this checkpoint. Verify with git status, CI and actual registry evidence; do not invent tags. Existing provisioned Compose files need explicit pin changes even when platform package updates.

## 9. Immediate resume command — CI triage

Run in Core, using the revision that failed CI:

```powershell
python -m pytest tests/unit/test_research_completion_patch.py::Tests::test_normal_chat_unaffected tests/unit/test_research_completion_patch.py::Tests::test_other_provider_unchanged tests/unit/test_research_turn_patch.py::Tests::test_normal_chat_unaffected -vv --tb=long --show-capture=all --log-cli-level=DEBUG
```

If assertions still hide the actual exception, inspect current test logging configuration (some older fixtures set `LOG.disabled = True`) and expose the swallowed orchestration exception in the test diagnostic. Obtain current versions of both failing test files and `orchestrator_core.py`. Compare the fake worker contract with real worker behavior. Do not blindly change assertions or bypass hooks. Re-run full CI after a narrow correction, and only then continue the release. The other-family audit is intentionally deferred.
