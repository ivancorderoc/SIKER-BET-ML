# App

Flask, server-rendered, in `app/`. Deployed on Render from `main` (`render.yaml`).

## Pages

- **APP-1** `/`, `/about` and `/promo` return 200. Any unknown URL returns a 404 page, never a 500.
- **APP-2** `/promo` lists the current NFL week's games from `models/upcoming.json`: games not yet played, from a file generated in the last eight days, with a spread and a total. Each card posts its game. Without such games the page still works with the manual form only.
- **APP-3** `POST /result` reads fields by name: `team_home_encoded`, `team_away_encoded`, `team_favorite_id_encoded`, `Spread_favorite`, `over_under_line`.

## Validation

- **APP-4** Home and away must differ; the favorite must be the home team, the away team or `PICK`; the favorite gives 0 to 30 points, typed with or without a minus (the iOS decimal pad has none), and the total goes from 25 to 70, with a decimal point or comma; the fields carry no `pattern`, the server validates; `PICK` requires a spread of 0 and a spread of 0 requires `PICK`. A failure returns 400 with the form, the user's values and a message.
- **APP-5** Missing or non-numeric fields return 400, never a 500.

## The pick

- **APP-6** The pick names the winner, shows the chance and the split bar, and folds the numbers behind it (spread from the home side, total, implied points, both Elos, the Elo gap) into "Behind this pick".
- **APP-7** For a game on this week's list, the pick shows a quarterback change as a heads-up and the injury report in the folded section.

- **APP-9** `GET /result` redirects to `/promo`. 404, 405 and 500 pages extend the site layout, so they carry the footer, and a 500 is logged with its traceback.
- **APP-10** Every response sends a Content-Security-Policy with `script-src 'self'` (no inline scripts or handlers), `X-Content-Type-Options: nosniff`, `Referrer-Policy` and `X-Frame-Options: DENY`. User input is always escaped.
- **APP-11** On mobile Safari the home photo scrolls without stutter and keeps its look: the hero's height uses `svh` (stable when the toolbar hides) and the photo's figure is its own layer (`transform: translateZ(0); contain: paint`). The photo files, filter, blend and background grain stay as they are.

## Design

- **APP-8** Every colour and font goes through `static/css/tokens.css`; focus is visible on every control; motion has a reduced-motion fallback. Hallmark's `sloplint --render` reports 0 FAIL. *(untested: checked by hand before a release)*
