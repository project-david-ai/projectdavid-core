"""Reserved native-ingestion payload namespace shared by both vector paths."""

MANAGED_MARKER = "__pd_native_ingestion_v1"


def validate_raw_metadata(metadata):
    """Raw clients must never impersonate a platform-managed point."""
    if any(MANAGED_MARKER in item for item in metadata):
        raise ValueError("Reserved native ingestion payload field.")
