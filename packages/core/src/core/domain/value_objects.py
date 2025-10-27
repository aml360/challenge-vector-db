from __future__ import annotations

from enum import StrEnum
from math import sqrt
from typing import TYPE_CHECKING, Annotated, ClassVar, Self

from pydantic import AfterValidator, BaseModel, ConfigDict
from pydantic_core import core_schema

if TYPE_CHECKING:
    from pydantic.annotated_handlers import (
        GetCoreSchemaHandler,
        GetJsonSchemaHandler,
    )
    from pydantic.json_schema import JsonSchemaValue


def _validate_numeric_vector(value: list[float]) -> list[float]:
    if not value:
        raise ValueError("Vector must be non-empty")
    return value


type NumericVector = Annotated[list[float], AfterValidator(_validate_numeric_vector)]


def _validate_index_vector_id(value: ID):
    """Ensure index vector identifiers embed both document and chunk ids."""

    parts = value.split("_", maxsplit=1)
    if len(parts) != 2:
        raise ValueError("Index vector ID must contain document and chunk identifiers")
    doc_id, chunk_id = (part.strip() for part in parts)
    if not doc_id or not chunk_id:
        raise ValueError("Document and chunk identifiers must be non-empty")
    _ = ID(doc_id)
    _ = ID(chunk_id)
    return value


# TODO: Refactor ID and IndexVectorID
class ID(str):
    """Simple identifier value object that trims and validates non-empty strings."""

    model_config: ClassVar[ConfigDict] = ConfigDict(validate_default=True)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, _source: type[object], _handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        _ = _handler

        def _validate(value: str | ID) -> ID:
            if isinstance(value, cls):
                return value
            return cls(str(value))

        return core_schema.no_info_after_validator_function(
            _validate,
            core_schema.str_schema(),
            serialization=core_schema.plain_serializer_function_ser_schema(str),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema_: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        json_schema: JsonSchemaValue = handler(core_schema_)
        json_schema.setdefault("type", "string")
        json_schema.setdefault("title", "ID")
        json_schema.setdefault("examples", ["lib_123"])
        return json_schema

    def __new__(cls, value: str) -> ID:
        stripped = value.strip()
        if not stripped:
            raise ValueError("ID must be a non-empty string")
        return str.__new__(cls, stripped)


type IndexVectorID = Annotated[ID, AfterValidator(_validate_index_vector_id)]


def make_index_vector_id(document_id: ID, chunk_id: ID) -> IndexVectorID:
    """Build a composite identifier for an indexed chunk."""
    # TODO: Use here the typeadapter
    return ID(f"{document_id}_{chunk_id}")


def split_index_vector_id(identifier: IndexVectorID) -> tuple[ID, ID]:
    """Return the document and chunk components embedded in an index vector id."""

    document_id, chunk_id = identifier.split("_", maxsplit=1)
    return ID(document_id), ID(chunk_id)


class Embedding(BaseModel):
    """Embedding value object ensuring numeric, non-empty vectors."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    value: NumericVector

    def normalized(self) -> Self:
        norm = sqrt(sum(component**2 for component in self.value))
        if norm == 0:
            return self
        return type(self)(value=[component / norm for component in self.value])


# TODO: Find the correct place for this.
class IndexType(StrEnum):
    BRUTEFORCE = "bruteforce"
    IVF_FLAT = "ivf_flat"
    IVF_PQ = "ivf_pq"
