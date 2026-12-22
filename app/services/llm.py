"""Errors of the text provider. Messages are shown to the owner in Telegram."""


class LLMError(RuntimeError):
    """Claude could not serve the request; the message says what to do about it."""


class LLMOutputError(LLMError):
    """Claude answered, but the answer is unusable (cut off, refused or off-schema)."""
