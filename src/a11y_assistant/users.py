"""Users of the API, each one identified by a secret key."""

from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator

from a11y_assistant.access import AccessLevel, User


class UserRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    level: Literal["public", "customer", "internal"]
    is_reviewer: bool = False
    key_sha256: str

    @model_validator(mode="after")
    def _reviewer_reads_everything(self) -> Self:
        # Drafts can quote internal documents.
        if self.is_reviewer and self.level != "internal":
            raise ValueError(f"{self.id}: a reviewer needs the internal level")
        return self


RECORDS = TypeAdapter(list[UserRecord])


class UserDirectory:
    def __init__(self, records: list[UserRecord]) -> None:
        self._users = {
            record.key_sha256: User(
                record.id, AccessLevel[record.level.upper()], record.is_reviewer
            )
            for record in records
        }

    def find(self, key: str) -> User | None:
        return self._users.get(_digest(key))


def load_users(path: Path) -> list[UserRecord]:
    return RECORDS.validate_json(path.read_bytes()) if path.exists() else []


def new_user(
    user_id: str, level: Literal["public", "customer", "internal"], *, reviewer: bool
) -> tuple[UserRecord, str]:
    """A user and their key. The record has only the hash of the key."""
    key = token_urlsafe(32)
    record = UserRecord(id=user_id, level=level, is_reviewer=reviewer, key_sha256=_digest(key))
    return record, key


def add_user(
    path: Path, user_id: str, level: Literal["public", "customer", "internal"], *, reviewer: bool
) -> str:
    """Store a new user and return the key. Only its hash is kept, so it is shown once."""
    records = load_users(path)
    if user_id in {record.id for record in records}:
        raise ValueError(f"the user {user_id} already exists")
    record, key = new_user(user_id, level, reviewer=reviewer)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(RECORDS.dump_json([*records, record], indent=2))
    return key


def _digest(key: str) -> str:
    # A fast hash is enough: the key is random and long, unlike a password.
    return sha256(key.encode()).hexdigest()
