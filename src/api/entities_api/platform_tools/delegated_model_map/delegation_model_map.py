def get_delegated_model(requested_model: str) -> str:
    """Preserve model symmetry across delegated executions."""
    if not isinstance(requested_model, str) or not requested_model.strip():
        raise ValueError("Delegation requires an explicit model.")

    return requested_model
