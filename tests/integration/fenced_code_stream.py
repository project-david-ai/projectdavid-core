"""
Project David — Fenced Code Streaming Diagnostic

Provider-agnostic integration test.

Uses an existing assistant and registered provider credential.
Captures native Core SSE output without SDK inference processing
or Portal Backend involvement.
"""

import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import httpx
from dotenv import load_dotenv
from projectdavid import Entity


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ENV_FILE = Path(__file__).resolve().parent / ".tests.env"

PROMPT = (
    "Give me an example of a JSON object inside a fenced "
    "Markdown code block, followed by a brief explanation."
)


def test_fenced_code_stream():

    load_dotenv(ENV_FILE, override=True)

    CORE_API_KEY = os.environ["DEV_PROJECT_DAVID_CORE_TEST_USER_KEY"].strip()
    ASSISTANT_ID = os.environ["ASSISTANT_ID"].strip()
    MODEL_ID = os.environ["MCP_TEST_MODEL_ID"].strip()
    PROVIDER_KEY_ID = os.environ["PROVIDER_KEY_ID"].strip()

    for name, value in {
        "DEV_PROJECT_DAVID_CORE_TEST_USER_KEY": CORE_API_KEY,
        "ASSISTANT_ID": ASSISTANT_ID,
        "MCP_TEST_MODEL_ID": MODEL_ID,
        "PROVIDER_KEY_ID": PROVIDER_KEY_ID,
    }.items():
        if not value:
            raise RuntimeError(f"Empty configuration value: {name}")

    # --------------------------------------------------------
    # 1. Initialise client
    # --------------------------------------------------------

    client = Entity(api_key=CORE_API_KEY)

    print("\nPROJECT DAVID — FENCED CODE DIAGNOSTIC")
    print("=" * 70)
    print(f"Core:         {client.base_url}")
    print(f"Assistant:    {ASSISTANT_ID}")
    print(f"Model:        {MODEL_ID}")
    print(f"Provider key: {PROVIDER_KEY_ID}")
    print(f"Environment:  {ENV_FILE}")

    start = time.perf_counter()

    # --------------------------------------------------------
    # 2. Verify assistant configuration
    # --------------------------------------------------------

    assistant = client.assistants.retrieve_assistant(ASSISTANT_ID)

    tools = getattr(assistant, "tools", None) or []
    deep_research = getattr(assistant, "deep_research", False)

    print(f"Tools:         {tools}")
    print(f"Deep research: {deep_research}")

    assert not tools, "Test requires an assistant without tools"
    assert not deep_research, "Deep research must be disabled"

    # --------------------------------------------------------
    # 3. Create thread
    # --------------------------------------------------------

    thread = client.threads.create_thread()

    print(f"\nThread:  {thread.id}")

    # --------------------------------------------------------
    # 4. Create message
    # --------------------------------------------------------

    message = client.messages.create_message(
        thread_id=thread.id,
        role="user",
        content=PROMPT,
        assistant_id=ASSISTANT_ID,
    )

    print(f"Message: {message.id}")

    # --------------------------------------------------------
    # 5. Create run
    # --------------------------------------------------------

    run = client.runs.create_run(
        assistant_id=ASSISTANT_ID,
        thread_id=thread.id,
        model=MODEL_ID,
        instructions="",
    )

    print(f"Run:     {run.id}")

    # --------------------------------------------------------
    # 6. Native Core inference request
    # --------------------------------------------------------

    payload = {
        "model": MODEL_ID,
        "thread_id": thread.id,
        "assistant_id": ASSISTANT_ID,
        "message_id": message.id,
        "run_id": run.id,
        "provider_key_id": PROVIDER_KEY_ID,
        "stream": True,
    }

    output = []
    events = []
    raw_lines = []
    event_counts = Counter()
    stream_done = False
    terminal_error = None

    log_file = Path(__file__).resolve().parent / (f"fenced-code-{run.id}.sse.log")

    print("\nPROMPT")
    print("=" * 70)
    print(PROMPT)

    print("\nRAW CORE SSE STREAM")
    print("=" * 70)

    try:
        with httpx.Client(
            base_url=client.base_url,
            headers={
                "X-API-Key": CORE_API_KEY,
                "Accept": "text/event-stream",
            },
            timeout=httpx.Timeout(600.0, connect=10.0),
        ) as http:

            with http.stream(
                "POST",
                "/v1/completions",
                json=payload,
            ) as response:

                print(f"Core HTTP status: {response.status_code}")

                response.raise_for_status()

                for line in response.iter_lines():

                    # Preserve the native SSE stream.
                    raw_lines.append(line)
                    print(line, flush=True)

                    if not line.startswith("data:"):
                        continue

                    data = line[5:].strip()

                    if not data:
                        continue

                    if data == "[DONE]":
                        stream_done = True
                        break

                    event = json.loads(data)

                    events.append(event)

                    kind = event.get("type", "unknown")
                    event_counts[kind] += 1

                    if kind in ("error", "failed"):
                        terminal_error = (
                            event.get("content")
                            or event.get("message")
                            or "Unknown inference error"
                        )
                        break

                    if kind == "content":
                        content = event.get("content")

                        if isinstance(content, str):
                            output.append(content)

    finally:
        elapsed = time.perf_counter() - start

        log_file.write_text(
            "\n".join(raw_lines),
            encoding="utf-8",
        )

        print("\n" + "=" * 70)
        print(f"Run ID:  {run.id}")
        print(f"Elapsed: {elapsed:.2f}s")
        print(f"Raw log: {log_file}")

    # --------------------------------------------------------
    # 7. Reconstruct assistant response
    # --------------------------------------------------------

    answer = "".join(output)

    print("\nRECONSTRUCTED MODEL RESPONSE")
    print("=" * 70)
    print(answer)

    print("\nRESPONSE REPRESENTATION")
    print("=" * 70)
    print(repr(answer))

    print("\nEVENT DISTRIBUTION")
    print("=" * 70)

    for kind, count in event_counts.items():
        print(f"{kind:<30} {count}")

    # --------------------------------------------------------
    # 8. Verify inference completed
    # --------------------------------------------------------

    if terminal_error:
        raise RuntimeError(f"Core emitted a terminal failure: {terminal_error}")

    assert stream_done, "Inference ended without [DONE]"

    assert answer.strip(), "Inference completed without answer content"

    # --------------------------------------------------------
    # 9. Inspect fenced JSON
    # --------------------------------------------------------

    has_json_fence = bool(
        re.search(
            r"^ {0,3}`{3,}json[ \t]*\r?\n",
            answer,
            flags=re.IGNORECASE | re.MULTILINE,
        )
    )

    json_block = re.search(
        r"^ {0,3}(`{3,})json[ \t]*\r?\n" r"([\s\S]*?)" r"^ {0,3}\1`*[ \t]*\r?$",
        answer,
        flags=re.IGNORECASE | re.MULTILINE,
    )

    has_complete_json_block = json_block is not None
    valid_json_object = False

    if json_block:
        try:
            parsed = json.loads(json_block.group(2))
            valid_json_object = isinstance(parsed, dict)
        except json.JSONDecodeError:
            pass

    # --------------------------------------------------------
    # 10. Diagnostic results
    # --------------------------------------------------------

    print("\nDIAGNOSTIC RESULTS")
    print("=" * 70)

    print(f"Stream completed:        {stream_done}")
    print(f"Response characters:     {len(answer)}")
    print(f"Contains backtick fence: {'```' in answer}")
    print(f"Contains JSON fence:     {has_json_fence}")
    print(f"Complete JSON block:     {has_complete_json_block}")
    print(f"Valid JSON object:       {valid_json_object}")
    print(f"Hot code events:         {event_counts['hot_code']}")
    print(f"Hot code output events:  {event_counts['hot_code_output']}")
    print(f"Tool call manifests:     {event_counts['tool_call_manifest']}")

    print(f"\nRUN_ID={run.id}")

    # --------------------------------------------------------
    # 11. Acceptance criteria
    # --------------------------------------------------------

    assert (
        event_counts["tool_call_manifest"] == 0
    ), "Unexpected tool invocation during diagnostic"

    assert (
        has_complete_json_block
    ), "Expected fenced JSON block absent from native Core content"

    assert valid_json_object, "Fenced block does not contain a valid JSON object"

    print("\nPASS: Core delivered a valid fenced JSON object.")


if __name__ == "__main__":
    test_fenced_code_stream()
