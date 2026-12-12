# Operations

- **OPS-1** Every push and pull request runs ruff and the full test suite in GitHub Actions (`uv sync --locked`).
- **OPS-2** Tuesdays at 11:17 Madrid time a scheduled task downloads the latest games, retrains, refreshes this week's games and pushes to `main` only if MODEL-6 holds and the tests pass. *(untested: scheduled task)*
- **OPS-3** Wednesdays, Fridays and Sundays at 12:13 a scheduled task refreshes `models/upcoming.json` only (lines and injury reports), runs the tests and pushes if the games changed. *(untested: scheduled task)*
- **OPS-4** Render deploys `main` only after its GitHub checks pass (`autoDeployTrigger: checksPass` in `render.yaml`).
- **OPS-5** CI loads the release and makes a pick with only the runtime dependencies Render installs (`uv sync --no-dev`).

## Commands

```bash
uv sync                                          # runtime + training + tests + ruff
uv run python -m sikerbet.train --refresh        # download, validate, train -> models/candidate/
uv run python -m sikerbet.train --refresh --promote   # ...and release to models/ if every gate passes
uv run python -m sikerbet.upcoming               # this week's games -> models/upcoming.json
uv run pytest                                    # every spec with a test
uv run ruff check src app tests experiments
```

Release gates checked by `--promote`: MODEL-6, MODEL-7, MODEL-9, MODEL-10. A failed gate exits with status 1 and keeps the deployed release.

Rollback: `git revert` the release commit on `main`; Render redeploys the previous files.
