# Operations

- **OPS-1** Every push and pull request runs the full test suite in GitHub Actions.
- **OPS-2** Tuesdays at 11:17 Madrid time a scheduled task downloads the latest games, retrains, refreshes this week's games and pushes to `main` only if MODEL-6 holds and the tests pass. *(untested: scheduled task)*
- **OPS-3** Wednesdays, Fridays and Sundays at 12:13 a scheduled task refreshes `models/upcoming.json` only (lines and injury reports), runs the tests and pushes if the games changed. *(untested: scheduled task)*
- **OPS-4** Render deploys `main` automatically. Setting its auto-deploy to wait for CI checks is recommended. *(manual setting)*

## Commands

```bash
pip install -r requirements-train.txt -r requirements-dev.txt
python -m sikerbet.train --refresh     # download, train, write models/
python -m sikerbet.upcoming            # this week's games -> models/upcoming.json
python -m pytest -q                    # every spec with a test
```
