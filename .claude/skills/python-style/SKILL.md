---
name: python-style
description: Python coding rules for bixverse-rs, covering the two PyO3 wheels in python/ (the bixverse single cell suite and the bixverse_gpu twins) over the Rust workspace. Use this skill whenever writing, editing, or reviewing Python code, including .py files or any code blocks tagged as Python. Covers beartype runtime validation, numpy at the boundary, polars (never pandas) for tables, frozen dataclass parameter bundles, match statements, type annotations, the astral toolchain (uv, ruff, ty), and a strong preference for functional/procedural code over heavy OOP. Apply these rules even when the user does not explicitly mention style.
---

# Python style (bixverse-rs)

## Hard rules
- Toolchain: `uv` for env and deps, `ruff` for lint and format, `ty` for type checking. No `pip`, no `poetry`, no `black`, no `isort`, no `mypy`.
- Type annotations on every function signature, including private ones. Use PEP 604 unions (`str | int`, `list[str] | None`), not `Union` or `Optional`.
- `@beartype` on every function for runtime type validation. Yes, including private helpers.
- Arrays cross the FFI boundary as `numpy` (`scipy.sparse` through the `sparse` extra). Tables (obs, var, results) are `polars`, and DuckDB holds what lives on disk. Never `pandas`: if a third-party returns a `pd.DataFrame`, convert it at the boundary with `pl.from_pandas(...)`.
- Array checks happen once, at the FFI boundary (`_validate.py`). Parameter ranges are checked once, in the bundle's `__post_init__` (`params/_checks.py`). `pandera` is not used here.
- The command line is `_cli.py` on `argparse`. No `click`.
- `pathlib.Path` over `os.path`. Use `Path(p).suffix` not `os.path.splitext`.
- British English in docstrings and comments: `normalise`, `serialise`, `behaviour`.
- Keyword-only arguments via `*` for anything optional or boolean-ish.
- No numerics in Python. Anything heavier than validation, array coercion and assembling result tables goes to the Rust workspace. The neural network code in `bixverse.nn` (torch, MLX, JAX) is the one exception.

## Functional and procedural by default
Python is not Java. Prefer plain functions and modules over classes. A class earns its place only when at least one of the following is true:

1. **It carries state that multiple methods need.** `SingleCells` (the store handle and its obs / var) and `CellLoader` are the cases here.
2. **It crosses a serialisation boundary.** The parameter bundles, whose field names match the keys the Rust structs deserialise.
3. **It is a structured record with behaviour.** Result records (`ScrubletRes`, `ScviFit`, ...).
4. **The framework demands it.** pytest fixtures, `nn.Module` subclasses, a `logging.Handler`.

If none of those apply, write a function. A `DataProcessor` class with a single `process()` method is a function with extra steps. A `ValidatorFactory` is almost always wrong.

### Structured records
- **Parameter bundles** are `@dataclass(frozen=True, kw_only=True, slots=True)`, flat as Rust sees them (`ScrubletParams(no_pcs=10, k=0)`, not nested blocks), with range checks in `__post_init__`. GPU bundles live in `bixverse_gpu.params`.
- **`dataclass`** for result records and internal records with no validation needs. `NamedTuple` where tuple unpacking is the point (`Batch`).

`pydantic` is not a dependency of this package. Do not add it.

### Inheritance
- One level is fine. Two is suspicious. Three means you are writing Java.
- Mixins are acceptable for cross-cutting concerns.
- Prefer composition over inheritance.

### Refactoring smell-tests
If you see one of these, push back:

- A class hierarchy where the leaves are all near-identical except for one string. Use a single class with that string as a field.
- `*Manager`, `*Handler`, `*Coordinator`, `*Helper`, `*Service` classes that wrap one function. Just use the function.
- `__init__` that only assigns arguments to `self` with no validation or derived state, paired with one or two methods. This is a closure pretending to be a class. Write a function.
- `@staticmethod` on more than one method of a class. The class is a namespace, not an object. Use a module instead.

## Polars
- Lazy by default where the caller can compose; materialise with `.collect()` as late as possible.
- Long expression chains are fine and preferred over intermediate variables. Each `.method()` on its own line.
- No polars in the numeric path: per-cell or per-gene numbers come back from Rust as arrays and are put into a frame at the end.

## Beartype
- Decorator goes immediately above the function, below any other decorator that depends on the wrapped signature.
- Beartype catches the wrong type. `_validate.py` and the bundles' `__post_init__` catch the wrong shape, dtype, range or string choice before the call reaches Rust.
- Constrained scalars use `Annotated[..., Is[...]]` (see `Verbose` in `_validate.py`) rather than a hand-written check.
- Do not silence beartype with `Any`. If you genuinely cannot type something, write a comment explaining why.

## Dispatch and control flow
- `match`/`case` for any dispatch with three or more branches, especially over string tags:

```python
match fdr_weighting:
    case "k-distance":
        connectivity = x.spatial_dist[nhood.to_numpy()]
    case "graph-overlap":
        connectivity = x.nhood_overlap[nhood.to_numpy()]
    case "none":
        connectivity = None
    case _:
        raise ValueError(f"Unknown fdr_weighting {fdr_weighting!r}.")
```

- Always have a `case _:` arm that raises a descriptive error.

## Error handling
- Bad input raises `ValueError` or `TypeError` at the boundary with a message naming the argument. Errors from Rust arrive as `bixverse.BixverseError`; do not wrap them again. A custom exception class only if callers need to catch it separately (`TableNotFoundError`).
- Catch narrow types. `except OSError as e: raise ValueError(...) from e` is fine; bare `except:` is not.
- Never swallow exceptions silently. If you intend to ignore one, log it and explain why in a comment.

## Docstrings
Google-style (`Args:`, `Returns:`, `Raises:`); mkdocstrings renders the `Args:` as a table, so write one line per parameter. Example from `_validate.py`:

```python
def check_indices(indices: Any, *, n_cells: int, name: str = "indices") -> np.ndarray:
    """Coerce cell indices into the contiguous ``uint32`` array Rust borrows.

    Args:
        indices: Array-like of cell indices.
        n_cells: Exclusive upper bound (cells, or genes for a gene subset).
        name: Argument name, used in error messages.

    Returns:
        A C-contiguous 1-D ``uint32`` array.

    Raises:
        TypeError: If the input does not hold integers.
        ValueError: If it is not 1-D, is empty, or holds an index outside
            ``[0, n_cells)``.
    """
```

Every public function gets one. Internal helpers get a one-line summary minimum. The first line of every public docstring ends up in the bundled agent skill's API index, so make it a real summary.

## Imports
- Top of file, three groups separated by blank lines: stdlib, third-party, first-party. Ruff handles ordering automatically with `ruff format`.
- Prefer explicit imports over `from x import *` (the `params` package re-export is the one deliberate exception).
- Module-level constants are upper case and sit at the top of the module.
- Section dividers as `#` boxes (`# Helpers #`), as the package already does.

## Logging
- Standard `logging` module. `_log.py` attaches the package handler, so messages show without any setup by the user.
- Never `print()` in library code. `print` is for scripts and notebooks.

## Project layout
- Two maturin projects. `python/bixverse/` is the package of the `bixverse` wheel (crate `crates/bixverse-py`, module `bixverse._bixverse`); `python/gpu/bixverse_gpu/` is the `bixverse-gpu` wheel (crate `crates/bixverse-gpu-py`). `crates/py-common` holds what both share at compile time. `python/` is its own cargo workspace root, apart from the one at the repo root.
- Keep `_bixverse.pyi` and `_bixverse_gpu.pyi` in step with the bindings.
- Public implementations sit in `bixverse/_core/`; the public modules (`pp.py`, `graph.py`, ...) re-export them.
- `bixverse/_skill/` is the agent skill shipped with the wheel for users, not a style guide. `references/api-index.md` is generated by `dev/gen_skill_api_index.py` and checked by `tests/test_agent_skill.py`: re-run it after changing a public name or docstring summary.
- Tests in `python/tests/`, run with `pytest`.
- Vignettes in `python/docs/vignettes/` are jupytext `.py` sources with generated `.ipynb` twins, built by `python/dev/vignettes.py`. Edit the `.py`, never the `.ipynb`.
- `pyproject.toml` declares dependencies, ruff and ty config. No `setup.py`, no `requirements.txt`. Python 3.11 or newer.
- Pin via `uv lock`. Commit the lockfile.

## Things to refuse to write
- `import pandas`
- Numerics in Python outside `bixverse.nn` (they go to the Rust workspace)
- A second check of something `_validate.py`, a bundle or Rust already checks
- `from typing import Optional, Union, List, Dict` (use built-ins and `|`)
- `pip install ...` in instructions (use `uv add` or `uv pip install`)
- Functions without type annotations
- Untyped `**kwargs` that swallow arbitrary keys
- `os.path.join` / `os.path.splitext` when `Path` is available
- Bare `except:` or `except Exception:` without re-raise
- `print()` in library code
- A class that exists only to hold one method (write the function)
- `*Factory`, `*Manager`, `*Service`, `*Helper` classes unless the framework actually demands it
- Multi-level inheritance hierarchies (more than one level deep) for plain data
- American spellings
