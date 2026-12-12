# Experiments

Questions asked while building v2, each answered on the same split as `sikerbet.train`: train up to 2019, test on 2020 onward, tuning on expanding folds that validate on 2016 to 2019. Run them from the repo root with `uv run --group experiments python experiments/<script>.py`.

| Script | Question | Answer |
| --- | --- | --- |
| `rest_and_kickoff.py` | Do rest days, Thursday games, prime time or a West Coast team at 1 pm ET add anything? | They change who wins (home team with 3+ extra rest days: 60.2 % vs 52.7 %), but the line already prices them: covers stay near 50 % and CV log loss does not improve. |
| `injuries_and_team_encoding.py` | Do injuries help? Label, one-hot or native categoricals for the teams? | Injuries are the strongest football signal tried (no-market model 63.6 % → 64.6 %), but add nothing next to the line. One-hot teams hurt (0.6157 vs 0.6071): a team's identity drifts over 18 seasons, Elo tracks it. |
| `optuna_vs_coarse_fine.py` | Optuna or a coarse-to-fine random search? | Same scores within noise; Optuna reaches the same CV loss in 7 to 10 trials instead of 32 to 65, so `sikerbet.train` uses it by default. |
| `synthetic_data.py` | Do synthetic rows (SMOTE, jittered copies, shuffled columns) help? | No. Accuracy stays at 66.7–66.9 % and log loss gets worse (0.6071 real only, 0.6136 SMOTE, 0.6179 shuffled rows): the classes are only 54/46, and invented games add noise, not information. |

The bookmakers' line sets the ceiling. Everything public that moves a result (rest, travel, injuries) is already in it by kickoff.
