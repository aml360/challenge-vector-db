# Coding agents notes

## Conventions

### Runtime and Commands

- Always run Python commands via `uv run` to ensure the project `.venv` is used.
  - Examples:
    - `uv run pytest`
    - `uv run poe test`
    - `uv run python -m api.app.main`
- Do not invoke `python` or `python3` directly in this repository.

### Pydantic v2: Invariants via Annotated Types

- Use `typing.Annotated` + `pydantic.AfterValidator` to encode invariants as types.
- This makes preconditions explicit and reusable, pushing validation to the edges.
- Trust the typechecker (pyright): avoid redundant runtime checks like isinstance on typed values; only enforce invariants not covered by types (e.g., non-empty lists).

Simple example (high-impact): ensure embeddings are unit-length vectors.

```python
from typing import Annotated
from pydantic import AfterValidator
import math

def _unit_vector(v: list[float]) -> list[float]:
    # Non-empty numeric vector; normalize to L2=1
    if not v:
        raise ValueError("Embedding must be non-empty")
    norm_sq = sum(x * x for x in v)
    if norm_sq == 0:
        raise ValueError("Embedding cannot be all zeros")
    norm = math.sqrt(norm_sq)
    return [x / norm for x in v]

UnitVector = Annotated[list[float], AfterValidator(_unit_vector)]
```

### Design Principle: Preconditions at the Boundaries

- Core modules assume invariants hold; they do not re-validate extensively.
- Callers (API, SDK, CLI) are responsible for satisfying preconditions using the refined types above.
- Prefer passing refined types (e.g., `NonEmptyString`, `NumericVector`) over raw `str`/`list[float]` for clarity and safety.
- Rely on static type checking: runtime validators should only check dynamic invariants (e.g., length, range) not enforceable by types alone.

### Error Handling Policy: Typed results over exceptions

- **Prefer** returning typed results (`Ok`/`Err`) in core/service code and raise only at adapters.
- **Document** all exceptions in docstrings under `Raises:` at integration boundaries.
- See the canonical `Result` types in `packages/core/core/result.py` for the project-standard implementation.
