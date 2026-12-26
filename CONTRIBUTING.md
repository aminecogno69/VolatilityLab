# Contributing

Bug reports, tests and documentation are as welcome as code. For a new model or data source, open an
issue first so we can agree on the scope.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync --all-extras
make check
```

`make check` runs the same lint, type, layer and test commands as the CI, and every Python example of the
documentation. `make docs` builds the documentation.

## Rules

- **Layers.** A module only imports the layers below it. `lint-imports` enforces this.
- **Units.** Models exchange variance per period, in squared decimal log returns.
- **Time.** Code never reads a value before its `available_at`.
- **Numbers.** A new calculation is tested against an independent one, not against its own output.
- **Data.** Do not commit market data. Tests use synthetic or fabricated values and no network.
- **Conclusions.** A colour, an icon or a sentence that says that a model is better must come from the answer
  of `Evaluation.compare`, never from a p-value alone.
- **Assumptions.** Record them in the provenance or raise an error. Never guess silently.

## Releases

Set the version in `pyproject.toml` and `CITATION.cff`, with the date of the release in the second one. Before
this date is known, leave it out and write `not released yet` in the changelog: the checks refuse a tag without it.
Run `uv lock`, describe the changes in `CHANGELOG.md` and merge. Then publish a GitHub release with the
tag `v` followed by the version. The `Release` workflow runs every check on that tag and publishes the
package to PyPI.
