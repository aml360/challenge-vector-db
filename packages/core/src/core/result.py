from dataclasses import dataclass
from typing import TypeVar, final

T = TypeVar("T")
E = TypeVar("E", bound=Exception)


@final
@dataclass(frozen=True, slots=True)
class Ok[T]:
    value: T


@final
@dataclass(frozen=True, slots=True)
class Err[E: Exception]:
    error: E


Result = Ok[T] | Err[E]
