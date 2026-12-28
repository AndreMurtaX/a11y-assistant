"""Who is asking, and what they are allowed to read."""

from dataclasses import dataclass
from enum import IntEnum


class AccessLevel(IntEnum):
    """Ordered on purpose: a user reads their own level and everything below it."""

    PUBLIC = 0
    CUSTOMER = 1
    INTERNAL = 2


@dataclass(frozen=True, slots=True)
class User:
    id: str
    level: AccessLevel
    is_reviewer: bool = False
