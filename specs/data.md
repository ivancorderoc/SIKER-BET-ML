# Data and features

## Sources

| Data | From | Since |
| --- | --- | --- |
| Games, scores, betting lines (spread, total, moneylines), roof, weather, rest, starting QBs | nflverse schedules via `nflreadpy.load_schedules()` | 1999 |
| Injury reports | `nflreadpy.load_injuries()` | 2009 |
| Snap counts | `nflreadpy.load_snap_counts()` | 2012 |

A snapshot of the schedules lives in `data/nflverse_games.csv` so a training run can be repeated.

## The pre-kickoff rule

- **DATA-1** Every feature for a game is computed only from information available before its kickoff. Changing a game's own score must not change any of its features.
- **DATA-2** History-based features (Elo, form) for a game use only games played strictly before it.
- **DATA-3** Team codes follow the app: `LVR` for the Raiders (OAK, LV), `LAR` for the Rams (STL, LA), `LAC` for the Chargers (SD).

## Features

Built in `sikerbet.features` (history) and `sikerbet.pipeline.PregameFeatures` (per game, inside the model).

| Feature | Definition | Where |
| --- | --- | --- |
| `spread_home` | Points the home team is favored by (negative: away favored) | input |
| `total_line` | Over/under | input |
| `home_implied`, `away_implied` | (total ± spread) / 2 | pipeline |
| `elo_home`, `elo_away` | Pre-game Elo: K 20, home edge 48, margin-of-victory multiplier, 2/3 carried into a new season (DATA-10) | history |
| `elo_diff` | elo_home + 48 (0 on a neutral field) − elo_away | pipeline |
| `elo_prob` | 1 / (1 + 10^(−elo_diff / 400)) | pipeline |
| `home_pd5` … `away_ats8` | Rolling form: point difference, points for and against over 5 games, win rate over 10, covers over 8 | history |
| `home_rest`, `away_rest`, `rest_diff` | Days since the previous game | input |
| `div_game`, `indoor`, `temp`, `wind`, `neutral`, `playoff` | Context; temp and wind are empty indoors | input |

- **DATA-4** `PregameFeatures` computes the same values at training and at serving: the app passes raw inputs, never derived features.
- **DATA-5** Humidity is not a feature: it is missing for 91 % of games since 2020.
- **DATA-8** A download is validated before it replaces `data/nflverse_games.csv`: required columns present, unique `game_id`, no fewer games than the snapshot, every played game since 2002 has a spread (|spread| ≤ 30) and a total (25–70), 32 teams in the latest season. A failed check stops the run and leaves the snapshot untouched.
- **DATA-9** Neutral-site games (London, Germany, Madrid…) get no home edge in the Elo gap, in training and in the app; this week's games carry the flag from nflverse `location`.
- **DATA-10** The Elo constants are K = 20, home edge = 48, season carry-over = 2/3. `team_state.json` records the home edge and the app refuses a release built with a different one.

## Injuries (shown, not modelled)

- **DATA-6** A starter is a player who averaged 60 % or more of his side's snaps over his last four games before the report (at least two games played).
- **DATA-7** A team's usual QB is its most frequent starter over its last six games. A different announced starter is a "QB change". The note lists the QB first, then up to six other starters marked Out, Doubtful or Questionable.
