# Development Guide

## Environment

Use Python 3.11 and an isolated virtual environment. The project metadata requires Python 3.11 or newer while explicitly excluding Python 3.13 and newer until compatibility is verified.

## Quality Gates

Before committing a change:

```bash
ruff format --check .
ruff check .
mypy src tests
pytest
```

## Contribution Boundaries

- Keep model-specific code behind module interfaces.
- Store configuration in typed settings or YAML, not in source constants.
- Do not commit datasets, weights, credentials, caches, or generated output.
- Document implementation status and avoid performance claims without reproducible results.
