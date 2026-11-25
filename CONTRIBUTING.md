# Contributing to FoodoBERT

## Setup

Requires Python 3.10+ and Git. Java is needed only for the ontology reasoner (`make demo`, `make kg-check`).

```bash
git clone <repository-url>
cd <repository-folder>
make setup                    # creates .venv and installs requirements-ci.txt
source .venv/bin/activate
```

Without Make:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-ci.txt
```

`requirements-ci.txt` is the light set CI uses (no torch). `requirements.txt` is the full set, including torch and transformers, needed to train or run the models. Model training needs a GPU and is not part of the normal contribution workflow.

## Make targets

Run `make help` for the full list.

| Target | What it does |
|---|---|
| `make setup` | Create `.venv` and install light dependencies |
| `make test` | Run the test suite (tests that need local data or torch skip themselves) |
| `make lint` | `ruff check .` |
| `make format` | Auto-format `src/` and `tests/` with ruff |
| `make check` | Lint, then tests |
| `make demo` | Run the ontology reasoner demo (needs Java) |
| `make kg-check` | Reasoner, competency questions and SHACL validation on the sample KG |
| `make kg-check-full` | The same checks on the full `kg.nt` (not in the repo) |

## Workflow

- Work on a branch, not directly on `main`: `feature/<description>` or `fix/<description>`.
- Before opening a pull request, run `make check`. CI runs the same lint and test commands.
- Write a short pull request description of what changed and why.
- Do not commit datasets, model checkpoints or the full KG files. `.gitignore` covers them.

### Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <description>`.

- Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`.
- Scopes: `data`, `corpus`, `tokenizer`, `training`, `ontology`, `kg`, `eval`, `infra`.

Example: `fix(tokenizer): handle unicode in ingredient strings`

## Code style

- Linter and formatter: Ruff, configured in `pyproject.toml`.
- Line length: 100.
- Import order: standard library, third-party, local (enforced by ruff).
- Type hints are encouraged. Public functions use Google-style docstrings.
- Keep claims in reports and docs tied to a result file in `evaluation/` or `reports/`.

## Project structure

See [docs/architecture.md](docs/architecture.md) for what each part does, and the [docs index](docs/README.md) for the report, slides, model card and datasheet.
