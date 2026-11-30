"""Capture GPT-OSS tool emissions at the REST/SSE boundary, before text parsing.

The caller still owns authorization, dispatch, cancellation and Run completion.
Calls are published on successful termination or a narrowly validated parser-error recovery.
"""

import json
import logging
import re
import uuid
from collections import Counter
from contextlib import aclosing

LOG = logging.getLogger(__name__)
_START = "<|start|>"
_CHANNEL = "<|channel|>"
_MESSAGE = "<|message|>"
_CALL = "<|call|>"
_END = "<|end|>"
_RETURN = "<|return|>"
_PREFIXES = (_START, _CHANNEL, "assistant" + _CHANNEL)
_NAME = re.compile(r"[A-Za-z0-9_-]+\Z")
_RECIPIENT = re.compile(r"(?:^|\s)to=functions\.([A-Za-z0-9_-]+)(?=\s|<|$)")
_MAX_RAW_CHARS = 512_000
_PARSER_ERROR = re.compile(
    r"Parse error: Failed to process token (\d+): Unexpected token \1 while expecting start token 200006\Z"
)
_RESEARCH_TOOLS = frozenset(
    {
        "read_scratchpad",
        "update_scratchpad",
        "append_scratchpad",
        "delegate_research_task",
        "perform_web_search",
        "read_web_page",
        "search_web_page",
        "scroll_web_page",
    }
)


def _arguments(value):
    result = json.loads(value) if isinstance(value, str) else value
    if not isinstance(result, dict):
        raise ValueError("GPT-OSS tool arguments must be a JSON object")
    return result


def merge_mirrored_calls(primary, secondary):
    """Merge two representations, preserving primary IDs and multiplicity."""

    def signature(call):
        return call["name"], json.dumps(_arguments(call["arguments"]), sort_keys=True)

    remaining = Counter(signature(call) for call in primary)
    merged = list(primary)
    for call in secondary:
        key = signature(call)
        if remaining[key]:
            remaining[key] -= 1
        else:
            merged.append(call)
    return merged


def parse_harmony(text):
    """Parse explicitly framed assistant output; never infer a name from JSON.

    The provider may strip the initial assistant/start marker. Custom functions
    use commentary, and the recipient can occur on either side of channel.
    An ordinary commentary message has no recipient and is not a tool call.
    """
    calls, messages = [], []
    while text.strip():
        text = text.lstrip()
        header, sep, rest = text.partition(_MESSAGE)
        if not sep or _CHANNEL not in header:
            raise ValueError("Incomplete GPT-OSS Harmony message header")
        if header.startswith(_START):
            header = header[len(_START) :]
        before, channel = header.split(_CHANNEL, 1)
        if before and not re.match(r"^assistant(?:\s|$)", before):
            raise ValueError("GPT-OSS Harmony message is not assistant output")
        channel_match = re.match(r"^(analysis|commentary|final)(?=\s|<|$)", channel)
        if not channel_match:
            raise ValueError("Invalid GPT-OSS Harmony channel")
        channel = channel_match.group(1)
        recipient = _RECIPIENT.search(header)
        if recipient:
            if channel != "commentary":
                raise ValueError("Custom GPT-OSS tool must use commentary channel")
            value, end = json.JSONDecoder().raw_decode(rest.lstrip())
            tail = rest.lstrip()[end:].lstrip()
            if not tail.startswith(_CALL):
                raise ValueError("GPT-OSS Harmony tool call has no call terminator")
            calls.append({"name": recipient.group(1), "arguments": _arguments(value)})
            text = tail[len(_CALL) :]
            continue
        if re.search(r"(?:^|\s)to=", header):
            raise ValueError("Unrecognized GPT-OSS Harmony recipient")
        markers = [
            (rest.find(tag), tag) for tag in (_END, _RETURN, _CALL) if tag in rest
        ]
        if markers:
            end, marker = min(markers)
            if marker == _CALL:
                raise ValueError("GPT-OSS Harmony call without function recipient")
            body, text = rest[:end], rest[end + len(marker) :]
        elif channel == "final":
            # Some REST servers strip the final stop token.
            body, text = rest, ""
        else:
            raise ValueError("Incomplete GPT-OSS Harmony message")
        messages.append(
            ("content" if channel == "final" else "reasoning_content", body)
        )
    return calls, messages


class GptOssWireCapture:
    def __init__(self, run_id, declared_tools=None, *, allow_provider_recovery=False):
        self.run_id = run_id
        self.calls = []
        self.recovered = False
        self._allow_provider_recovery = allow_provider_recovery
        self._declared = {
            tool["function"]["name"]: tool["function"].get("parameters")
            for tool in (declared_tools or [])
            if tool.get("type") == "function" and tool.get("function", {}).get("name")
        }
        self._pending = {}
        self._name_fragments = {}
        self._mode = None
        self._text = ""
        self._finish = None
        self._done = False
        self._malformed = False
        self._frames = 0
        self._tool_frames = 0
        self._reasoning_frames = 0

    def _native(self, fragments):
        for fragment in fragments:
            index = fragment.get("index", 0)
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise ValueError("Invalid GPT-OSS tool call index")
            if fragment.get("type") not in (None, "function"):
                raise ValueError("Invalid GPT-OSS tool call type")
            call = self._pending.setdefault(index, {"name": "", "arguments": ""})
            call_id = fragment.get("id")
            if call_id:
                if not isinstance(call_id, str) or call.get("id", call_id) != call_id:
                    raise ValueError("GPT-OSS tool call changed its provider ID")
                call["id"] = call_id
            function = fragment.get("function") or {}
            name, args = function.get("name"), function.get("arguments")
            if name:
                names = self._name_fragments.setdefault(index, [])
                if len(names) < 32:
                    names.append(name[:128])
                call["name"] += name
            if args is not None:
                call["arguments"] += (
                    json.dumps(args) if isinstance(args, dict) else args
                )

    def _content(self, text):
        if not text:
            return ""
        if self._mode == "plain":
            return text
        self._text += text
        if len(self._text) > _MAX_RAW_CHARS:
            raise ValueError("GPT-OSS Harmony buffer limit exceeded")
        if self._mode == "harmony":
            return ""
        probe = self._text.lstrip()
        if any(probe.startswith(prefix) for prefix in _PREFIXES):
            self._mode = "harmony"
            return ""
        if any(prefix.startswith(probe) for prefix in _PREFIXES):
            return ""
        self._mode = "plain"
        result, self._text = self._text, ""
        return result

    def _complete_native_count(self):
        count = 0
        for call in self._pending.values():
            try:
                if _NAME.fullmatch(call["name"]):
                    _arguments(call["arguments"])
                    count += 1
            except (ValueError, TypeError):
                pass
        return count

    def _recover_parser_error(self, error):
        # A complete JSON object alone is not proof of a completed tool turn.
        # Permit only this observed provider parser failure and one declared,
        # schema-valid research function with a stable provider ID.
        if not isinstance(error, dict) or error.get("type") != "internal_error":
            return False
        if not _PARSER_ERROR.fullmatch(str(error.get("message", ""))):
            return False
        if (
            self._malformed
            or self._done
            or self._mode == "harmony"
            or self._finish not in (None, "tool_calls")
            or len(self._pending) != 1
        ):
            return False
        call = next(iter(self._pending.values()))
        name = call["name"]
        schema = self._declared.get(name)
        if (
            name not in _RESEARCH_TOOLS
            or not isinstance(schema, dict)
            or not call.get("id")
        ):
            LOG.warning(
                "OSS_WIRE_RECOVERY_REJECTED run=%s reason=identity_or_schema",
                self.run_id,
            )
            return False
        try:
            from jsonschema import validate

            args = _arguments(call["arguments"])
            validate(instance=args, schema=schema)
            if set(args) - set(schema.get("properties", {})):
                raise ValueError("Undeclared arguments")
        except Exception as exc:
            LOG.warning(
                "OSS_WIRE_RECOVERY_REJECTED run=%s reason=%s",
                self.run_id,
                type(exc).__name__,
            )
            return False
        self.calls = [{**call, "arguments": args}]
        self.recovered = True
        LOG.warning(
            "OSS_WIRE_RECOVERED run=%s tool=%s id=%s provider_finish=%r",
            self.run_id,
            name,
            call["id"],
            self._finish,
        )
        return True

    def _anonymous_empty_slots(self):
        """Ignore anonymous empty-object slots anywhere in a valid native batch.

        Never guess a recipient or discard a partially identified invocation.
        Require explicit successful termination and validate every retained call.
        """
        slots = {
            index
            for index, call in self._pending.items()
            if not call.get("id")
            and not call["name"]
            and not self._name_fragments.get(index)
            and call["arguments"].strip() == "{}"
        }
        if not slots:
            return set()

        def reject(reason, index=None, detail=None):
            LOG.warning(
                "OSS_WIRE_EMPTY_SLOTS_REJECTED run=%s reason=%s index=%s detail=%s "
                "slots=%s finish=%r done=%s malformed=%s mode=%s",
                self.run_id,
                reason,
                index,
                detail,
                sorted(slots),
                self._finish,
                self._done,
                self._malformed,
                self._mode,
            )
            for i, c in sorted(self._pending.items()):
                try:
                    _arguments(c["arguments"])
                    valid_json = True
                except (ValueError, TypeError):
                    valid_json = False
                LOG.warning(
                    "OSS_WIRE_BATCH_SLOT run=%s index=%d id=%r name=%s fragments=%s "
                    "arguments_len=%d valid_json=%s empty_object=%s declared=%s",
                    self.run_id,
                    i,
                    c.get("id"),
                    ascii(c["name"][:256]),
                    ascii(self._name_fragments.get(i, [])),
                    len(c["arguments"]),
                    valid_json,
                    c["arguments"].strip() == "{}",
                    c["name"] in self._declared,
                )
            return set()

        if (
            self._finish != "tool_calls"
            or not self._done
            or self._malformed
            or self._mode == "harmony"
        ):
            return reject("termination_or_mode")
        retained = {i: c for i, c in self._pending.items() if i not in slots}
        if not retained:
            return reject("no_identified_calls")
        ids = set()
        index = None
        try:
            from jsonschema import validate

            for index, call in retained.items():
                name, call_id = call["name"], call.get("id")
                schema = self._declared.get(name)
                if name not in _RESEARCH_TOOLS:
                    return reject("not_research_tool", index)
                if not isinstance(schema, dict):
                    return reject("missing_declared_schema", index)
                if not call_id:
                    return reject("missing_provider_id", index)
                if call_id in ids:
                    return reject("duplicate_provider_id", index)
                args = _arguments(call["arguments"])
                validate(instance=args, schema=schema)
                if set(args) - set(schema.get("properties", {})):
                    return reject("undeclared_arguments", index)
                ids.add(call_id)
        except Exception as exc:
            # Do not log exception text: jsonschema may include argument values.
            return reject(type(exc).__name__, index, getattr(exc, "validator", None))
        LOG.warning(
            "OSS_WIRE_EMPTY_SLOTS_IGNORED run=%s indices=%s retained=%s",
            self.run_id,
            sorted(slots),
            [(i, c["name"]) for i, c in sorted(retained.items())],
        )
        return slots

    async def frames(self, raw_stream):
        """Pass ordinary SSE frames through; retain native and Harmony calls.

        Fail closed except for the explicitly validated research parser-error case.
        Native calls are collected here instead of being reinterpreted as text.
        """
        async with aclosing(raw_stream):
            async for frame in raw_stream:
                if not isinstance(frame, dict):
                    raise ValueError("Expected JSON REST frame from GPT-OSS")
                self._frames += 1
                if frame.get("error"):
                    LOG.warning(
                        "OSS_WIRE_ERROR run=%s frames=%d native_frames=%d pending=%d complete_json=%d harmony=%s reasoning_frames=%d",
                        self.run_id,
                        self._frames,
                        self._tool_frames,
                        len(self._pending),
                        self._complete_native_count(),
                        self._mode == "harmony",
                        self._reasoning_frames,
                    )
                    if self._allow_provider_recovery and self._recover_parser_error(
                        frame["error"]
                    ):
                        # Local tool-turn boundary, NOT a provider success claim.
                        yield {
                            "choices": [{"delta": {}, "finish_reason": "tool_calls"}]
                        }
                        return
                    yield frame  # Existing normalizer records the provider error and raises.
                    return
                if frame.get("_projectdavid_sse_malformed") or frame.get(
                    "malformed_frame"
                ):
                    self._malformed = True
                if frame.get("_projectdavid_sse_done"):
                    self._done = True
                    continue  # Re-emit only after buffered text has been delivered.
                choices = frame.get("choices") or []
                if not choices:
                    yield frame
                    continue
                choice = dict(choices[0])
                delta = dict(choice.get("delta") or {})
                fragments = delta.pop("tool_calls", None)
                if fragments:
                    self._tool_frames += 1
                    self._native(fragments)
                if delta.get("reasoning"):
                    self._reasoning_frames += 1
                    if not delta.get("reasoning_content") and not delta.get("thinking"):
                        delta["reasoning_content"] = delta["reasoning"]
                if delta.get("content"):
                    delta["content"] = self._content(delta["content"])
                if choice.get("finish_reason"):
                    self._finish = choice["finish_reason"]
                choice["delta"] = delta
                yield {**frame, "choices": [choice, *choices[1:]]}

        successful = not self._malformed and (
            self._finish in ("stop", "tool_calls")
            or (self._finish is None and self._done)
        )
        if successful:
            native = []
            empty_slots = (
                self._anonymous_empty_slots()
                if self._allow_provider_recovery
                else set()
            )
            for index, call in sorted(self._pending.items()):
                if index in empty_slots:
                    continue
                if not _NAME.fullmatch(call["name"]):
                    LOG.warning(
                        "OSS_WIRE_INVALID_NAME run=%s index=%d id=%r name=%s fragments=%s "
                        "name_len=%d arguments_len=%d empty_object=%s finish=%r done=%s declared=%s",
                        self.run_id,
                        index,
                        call.get("id"),
                        ascii(call["name"][:256]),
                        ascii(self._name_fragments.get(index, [])),
                        len(call["name"]),
                        len(call["arguments"]),
                        call["arguments"].strip() == "{}",
                        self._finish,
                        self._done,
                        sorted(self._declared),
                    )
                    raise ValueError("GPT-OSS tool call missing a valid function name")
                native.append({**call, "arguments": _arguments(call["arguments"])})
            ids = [call["id"] for call in native if call.get("id")]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate GPT-OSS provider call ID across indices")
            harmony, messages = [], []
            if self._mode == "harmony":
                harmony, messages = parse_harmony(self._text)
            elif self._text:
                if self._text.strip() and any(
                    p.startswith(self._text.lstrip()) for p in _PREFIXES
                ):
                    raise ValueError("Incomplete GPT-OSS Harmony start marker")
                messages = [("content", self._text)]
            for field, text in messages:
                if text:
                    yield {"choices": [{"delta": {field: text}, "finish_reason": None}]}
            self.calls = merge_mirrored_calls(native, harmony)
            if self.calls and not self._declared:
                self.calls = []
                raise ValueError("GPT-OSS emitted tool calls without declared tools")
            for call in self.calls:
                if not call.get("id"):
                    call["id"] = f"call_{uuid.uuid4().hex[:24]}"
            LOG.info(
                "OSS_WIRE_COMPLETE run=%s frames=%d native_frames=%d native_calls=%d harmony_calls=%d merged=%d finish=%r done=%s",
                self.run_id,
                self._frames,
                self._tool_frames,
                len(native),
                len(harmony),
                len(self.calls),
                self._finish,
                self._done,
            )
        if self._done:
            yield {"_projectdavid_sse_done": True, "malformed_frame": self._malformed}
