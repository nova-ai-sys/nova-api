"""A chat is named after what the user typed, not after an attached file."""

from __future__ import annotations

from api.routes import _derive_session_title

_FILE = "[Attached files]\n--- notes.md ---\n# Notes\n\nA long text.\n\n"


def _title(content: str) -> str:
    return _derive_session_title([{"type": "human", "content": content}])


def test_plain_message_is_its_own_title():
    assert _title("Hello there") == "Hello there"


def test_attached_text_is_left_out_of_the_title():
    assert _title(_FILE + "[Message]\nWhat is this about?") == "What is this about?"


def test_files_alone_are_named_after_the_files():
    assert _title(_FILE) == "notes.md"
