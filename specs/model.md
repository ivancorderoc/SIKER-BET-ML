# Model

## What ships

A scikit-learn `Pipeline`: `PregameFeatures` → median imputer → scaler → logistic regression, on `spread_home`, `total_line`, `home_implied`, `away_implied`, `elo_diff`, `elo_prob`. Output: the home team's win probability. Saved as `models/model.joblib` with its metadata and a version (`<data date>.<time>`).

## How it is judged

- **MODEL-1** Split by season, never at random. Train 2002–2019, test 2020 onward. Seasons 1999–2001 only warm up the Elo.
- **MODEL-2** Tuning uses expanding folds that validate on 2016, 2017, 2018 and 2019. The test seasons are used once, after every choice is made.
- **MODEL-3** The feature set and the hyperparameters are chosen by mean CV log loss, never by a test score. The shipped family is always logistic regression, because the app installs scikit-learn only; LightGBM and CatBoost are tuned and reported for comparison.
- **MODEL-4** Hyperparameters are searched with Optuna (TPE, median pruning per fold). `--search coarse-fine` stays available for comparison.
- **MODEL-5** The report includes the baselines (always home, always the favorite, logistic regression on the spread alone) and the v1 recipe with and without its leak.

## When a model may ship

- **MODEL-6** Test accuracy at least 64 %, and no more than 1 point below always picking the betting favorite.
- **MODEL-7** Predicted probabilities stay strictly between 0 and 1, and a bigger spread for the home team never lowers its probability.
- **MODEL-8** The final model is refit on every season to date with the chosen settings before it ships.
- **MODEL-9** Calibration on the test seasons: the report holds ten equal-count reliability bins, the expected calibration error and the slope and intercept of a logistic fit on logit(p). A model ships only if |slope − 1| < 0.15.
- **MODEL-10** A model ships only if its data is no older than the deployed release's and its test log loss is no more than 0.002 above the deployed release's.
- **MODEL-11** `--promote` copies every release file to a staging folder first, then swaps each in with an atomic rename, so a crash never leaves half a release.

## Known limits

No public feature tried (form, rest, kickoff slot, weather, injuries, team identity) beats the betting line; see `experiments/README.md`. The model's value is a calibrated probability, not a better pick than the favorite.
