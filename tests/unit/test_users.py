from pathlib import Path

import pytest

from a11y_assistant.access import AccessLevel, User
from a11y_assistant.users import UserDirectory, add_user, load_users


def test_the_key_finds_the_user_and_is_not_stored(tmp_path: Path) -> None:
    file = tmp_path / "var" / "users.json"
    add_user(file, "bob", "public", reviewer=False)
    key = add_user(file, "ana", "customer", reviewer=False)

    directory = UserDirectory(load_users(file))
    assert directory.find(key) == User("ana", AccessLevel.CUSTOMER)
    assert directory.find(key + "x") is None
    assert key not in file.read_text(encoding="utf-8")


def test_an_existing_user_is_not_replaced(tmp_path: Path) -> None:
    file = tmp_path / "users.json"
    add_user(file, "ana", "public", reviewer=False)

    with pytest.raises(ValueError, match="already exists"):
        add_user(file, "ana", "internal", reviewer=False)


def test_a_reviewer_needs_the_internal_level(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="internal level"):
        add_user(tmp_path / "users.json", "ana", "customer", reviewer=True)
