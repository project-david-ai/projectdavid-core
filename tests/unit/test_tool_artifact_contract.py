import pytest

from src.api.entities_api.orchestration.tool_abi import ToolArtifact, ToolResultEnvelope


def test_artifact_references_are_additive_and_deduplicated():
    artifact = ToolArtifact("file_test")
    result = ToolResultEnvelope(content="ok", artifacts=(artifact, artifact))
    assert result.artifacts == (artifact,)
    assert result.to_legacy_result() == {"content": "ok", "is_error": False}
    assert ToolResultEnvelope.from_legacy_result("ok").artifacts == ()


@pytest.mark.parametrize("value", [None, "", " ", 123])
def test_empty_or_invalid_artifact_reference(value):
    with pytest.raises(ValueError):
        ToolArtifact(value)


def test_artifact_requires_typed_reference():
    with pytest.raises(TypeError):
        ToolResultEnvelope(content="ok", artifacts=({"file_id": "file_test"},))
