# App

Flask, server-rendered, in `app/`. Deployed on Render from `main` (`render.yaml`).

## Pages

- **APP-1** `/`, `/about` and `/promo` return 200. Any unknown URL returns a 404 page, never a 500.
- **APP-2** `/promo` lists the current NFL week's games from `models/upcoming.json` when it exists; each card posts its game. Without the file the page still works with the manual form only.
- **APP-3** `POST /result` reads fields by name: `team_home_encoded`, `team_away_encoded`, `team_favorite_id_encoded`, `Spread_favorite`, `over_under_line`.

## Validation

- **APP-4** Home and away must differ; the favorite must be the home team, the away team or `PICK`; the spread goes from −30 to 0 and the total from 30 to 64. A failure returns 400 with the form, the user's values and a message.
- **APP-5** Missing or non-numeric fields return 400, never a 500.

## The pick

- **APP-6** The pick names the winner, shows the chance and the split bar, and folds the numbers behind it (spread from the home side, total, implied points, both Elos, the Elo gap) into "Behind this pick".
- **APP-7** For a game on this week's list, the pick shows a quarterback change as a heads-up and the injury report in the folded section.

## Design

- **APP-8** Every colour and font goes through `static/css/tokens.css`; focus is visible on every control; motion has a reduced-motion fallback. Hallmark's `sloplint --render` reports 0 FAIL. *(untested: checked by hand before a release)*
