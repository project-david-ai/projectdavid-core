# GPT-OSS wire protocol

Project David engineering runbook · 2026-11-29

**Status:** Explicit Harmony stop sequences demonstrated a substantial improvement on Together GPT-OSS 120B research tool turns. The shared-provider patch and Hyperbolic candidate are locally tested, not yet live-validated. Full research completion and no-tool synthesis require verification.

## 1. Protocol contract

GPT-OSS 20B and 120B use OpenAI Harmony. The model's inference backend must correctly render the conversation, terminate assistant actions, and parse the resulting messages.

| Token | ID | Meaning |
| --- | ---: | --- |
| `<\|start\|>` | 200006 | Start message |
| `<\|call\|>` | 200012 | End generation for a tool invocation |
| `<\|return\|>` | 200002 | End generation for a final response |

For providers that honour explicit Harmony stop strings before or during native parsing, send:

```python
stop=["<|call|>", "<|return|>"]
```

These are model-level action boundaries, not general-purpose stop strings for other LLMs. An OpenAI-compatible HTTP interface does not guarantee identical parsing or special-token semantics. A self-hosted inference engine should use Harmony's assistant-action stop token IDs where supported. Do not replace a working provider's native stop handling without testing it.

References: [Harmony response format](https://developers.openai.com/cookbook/articles/openai-harmony), [official Harmony library](https://github.com/openai/harmony), [GPT-OSS vLLM integration](https://developers.openai.com/cookbook/articles/gpt-oss/run-vllm).

## 2. Architecture and ownership

Project David uses its own asynchronous REST/SSE client, not the Together SDK.

```text
Provider-specific GPT-OSS worker
  -> GptOssBaseWorker: role, context, request options
  -> AsyncUnifiedInferenceClient: HTTP POST and SSE decoding
  -> GptOssWireCapture: native fragments and explicit Harmony framing
  -> existing delta normalizer / structured-call normalization
  -> orchestration: authorization, dispatch, tool results, next turn
```

| Source (relative to `src/api/entities_api/`) | Responsibility |
| --- | --- |
| `clients/unified_async_client.py` | Shared request kwargs; SSE JSON and `[DONE]` tracking |
| `clients/gpt_oss_wire.py` | Capture raw native tool deltas before text normalization; recovery gating |
| `orchestration/workers/base_workers/gpt_oss_base.py` | Shared request options and research wire integration |
| `orchestration/workers/togeterai/together_gpt_oss.py` | Together provider configuration |
| `hb_gpt_oss.py` (existing provider directory) | Hyperbolic provider configuration; resolve repository path before copying |

The shared HTTP client forwards extra request parameters unchanged. No provider SDK, transport rewrite or orchestration redesign is required for the explicit-stop change.

## 3. Incident record

### Observed failures

Together streamed native calls with a valid name, ID and JSON arguments, then emitted:

```text
Parse error: Failed to process token 200012: Unexpected token 200012 while expecting start token 200006
```

Other streams ended with `finish_reason=tool_calls` and `[DONE]` but included anonymous slots. Some contained `{}` and appeared between legitimate calls; others contained hundreds of characters of valid JSON but no function name or call ID. These cannot safely be assigned a recipient from their shape or their position.

A non-streaming experiment reached Together and returned HTTP 500 with `code=harmony_parsing_failed` and the same token error. This establishes an upstream failure for that request and rules out streaming-only parsing as the sole cause. It does not prove the exact internal Together implementation defect. Buffered mode was reverted.

### Working mitigation

Explicit `stop` strings were sent through the authenticated streaming core for Together research turns with declared tools. The supplied post-patch trace contains 40 clean single-native-call captures, with `finish='tool_calls'` and `done=True`, and at least one successful delegated worker return (`DELEGATE_SUCCESS`, 2334 characters). These calls did not need parser-error recovery.

One worker later entered a synthesis turn without declared tools. The earlier request condition omitted the stops in that phase. The provider returned `tool_calls` with no captured calls, followed by an anonymous nonempty tool slot on the next turn (`declared=[]`). The patch below extends explicit stops across all opted-in research turns, including no-tool synthesis. This extension is not yet proven live.

Evidence: Project David core traces supplied 2026-11-29, particularly the buffered HTTP 500 trace at 23:15 UTC and the explicit-stop trace at 23:19–23:22 UTC. Do not treat a clean capture count as proof that every research run finished successfully.

## 4. Provider policy (proposed shared patch)

The flags are independent. All default to false in `GptOssBaseWorker`.

| Flag | Meaning |
| --- | --- |
| `CAPTURE_RESEARCH_WIRE` | Intercept native SSE / explicit Harmony calls for research supervisor and worker |
| `EXPLICIT_HARMONY_STOP` | Send both Harmony stop strings on research turns, even with no tools |
| `RECOVER_TOGETHER_WIRE` | Enable narrowly constrained recovery for the observed Together failure modes |

| Provider | Capture | Explicit stops | Together recovery | Evidence |
| --- | --- | --- | --- | --- |
| Together | True | True | True | Existing tool-turn improvement observed; synthesis extension pending |
| Hyperbolic candidate | True | True | False | Local checks only; live REST semantics unverified |
| Other GPT-OSS workers | False | False | False | Opt in only after provider validation |

Ordinary chat and non-research roles remain unchanged by these research flags. Non-GPT-OSS workers are outside this change. Do not add provider-specific error heuristics to the shared transport. Do not infer that a provider accepts explicit stops merely because it exposes an OpenAI-compatible endpoint.

## 5. Capture and recovery rules

- Accumulate native `delta.tool_calls` fragments by index. Preserve names, argument fragments and stable provider IDs. Accept explicit Harmony framing separately; merge mirrored representations without collapsing genuine repeated invocations.
- Treat SSE `[DONE]`, finish reason, HTTP/provider errors and malformed frames as distinct signals. JSON completeness alone is not proof of a complete tool turn.
- Keep existing normalizer and orchestration authorization/dispatch in charge. Normal successful wire capture is not by itself a schema or authorization guarantee.
- Together parser-error recovery is limited to the observed internal-error signature, one identified allowlisted research tool, a provider ID, declared schema, complete JSON object, schema validation, and no undeclared arguments; reject malformed or ambiguous streams. It creates a local tool-turn boundary, not a claim of provider success.
- Together anonymous-empty-slot recovery requires successful explicit `tool_calls` + `[DONE]`, a clean native stream, and valid identified retained research calls with unique IDs and schema-valid arguments. Anonymous exact `{}` slots may be interleaved. Never discard an anonymous nonempty argument object or invent its name. Never apply this exception automatically to other providers.
- In the shared patch, captured calls without declared tools are rejected rather than published. Do not silently convert a malformed tool turn into successful final synthesis. Any legacy text-call routing remains subject to the existing orchestration boundary.
- Preserve tool results with the matching original call ID in subsequent native context. Keep synthetic IDs distinct from provider-issued IDs; the existing normal path can assign one if absent. Recovery requires the actual provider ID.

## 6. Provider acceptance checklist

Use the existing authenticated Project David runtime. Do not request raw API keys or log credentials. A standalone probe previously failed authentication; it did not establish inference behaviour.

1. Confirm the provider uses the expected GPT-OSS model and native tool contract. Verify documented request support; if special-token semantics are unknown, treat the flag as experimental.
2. Use a small controlled research prompt that produces a supervisor call, delegated worker calls, a matching tool result, and final synthesis. Include a zero-argument tool and a fragmented nonempty argument payload.
3. Observe `OSS_HARMONY_STOP_REQUEST` on tool-bearing **and no-tool** research turns. Require clean named calls, correct IDs, and a genuine final response; check that the orchestration run reaches its completed state.
4. Compare against baseline where needed. Confirm no unexpected calls during synthesis, no recovery on the newly onboarded provider, no duplicated dispatch, no loss of tool results, and correct worker-to-supervisor return. Repeat across several runs and both supported GPT-OSS sizes where available.
5. Verify ordinary GPT-OSS chat and unrelated model providers are unchanged. Check cancellation, malformed frames, truncation and authorization errors. Record provider, model ID, request options, build version and observed terminal states.
6. Only after live validation consider release/rebuild. If the provider rejects, strips, ignores or misclassifies explicit stops, disable that provider's explicit-stop flag and investigate its native parser contract. Do not generalize Together's recovery policy.

## 7. Runtime diagnostics and hot-patch workflow

```powershell
docker logs --since 1m -f fastapi_cosmic_catalyst 2>&1 |
    Select-String -Pattern 'OSS_HARMONY_|OSS_WIRE_|L3 AGENT MANIFEST|Turn \d+ start|DELEGATE_SUCCESS|DELEGATE_FAILURE|PROVIDER_ERROR|PROVIDER_FINISH'
```

| Marker | Interpretation |
| --- | --- |
| `OSS_HARMONY_STOP_REQUEST` | Shared worker requested explicit stops; not evidence provider honoured them |
| `OSS_WIRE_COMPLETE` | Capture reached its completion path; inspect `native_calls`, `merged`, `finish`, `done` |
| `OSS_WIRE_RECOVERED` | Narrow Together parser-error recovery executed |
| `OSS_WIRE_EMPTY_SLOTS_IGNORED` | Narrow Together empty-slot recovery executed |
| `OSS_WIRE_INVALID_NAME` / `OSS_WIRE_EMPTY_SLOTS_REJECTED` | Ambiguous or invalid capture; inspect batch metadata, not guessed function identities |
| `L3 AGENT MANIFEST` | Batch reached existing dispatch preparation; not proof each tool succeeded |
| `DELEGATE_SUCCESS` | Worker output captured; not proof of supervisor run completion |
| `PROVIDER_FINISH` | Provider/normalizer terminal state; correlate with actual run status |

Expected healthy native call: `native_calls=1`, `merged=1`, `finish='tool_calls'`, `done=True`. One call per turn is the observed Together mitigation outcome, not a universal assertion for all providers. Expected no-tool synthesis: no captured calls, final text and normal `stop` with `[DONE]`. A `tool_calls` finish without calls is anomalous and requires investigation.

From the Windows core repo, check each patch with `git apply --check`, apply it, copy changed sources to the corresponding `/app/src/api/entities_api/...` paths in `fastapi_cosmic_catalyst`, compile in the container using `python -m py_compile`, restart, then reproduce through the Playground. Back up only the files you intend to change if required. Do not reset unrelated working-tree changes. Reverse the specific patch (after checking with `git apply -R --check`) and re-copy the reverted sources if necessary. Keep the proven Together stop mitigation when rolling back the later shared experiment.

## 8. Local verification of this candidate

The shared patch was applied against a reconstructed post-stop baseline (uploaded base and wire sources, original Together source plus the known capture flag, prior stop patch). All three changed modules and the Hyperbolic replacement compile. Sixteen request-condition combinations and ten synthetic wire cases passed, covering normal capture, provider-error recovery gating, anonymous empty-slot recovery gating, clean synthesis and rejection of captured calls without declared tools. The repository's full test suite and live provider runs were not executed in this environment.

**Engineering rule:** fix model action termination at the provider boundary first. Capture what is actually emitted; never reconstruct missing tool identities from their arguments. Keep provider-specific exceptions explicit, narrow, testable and reversible.
