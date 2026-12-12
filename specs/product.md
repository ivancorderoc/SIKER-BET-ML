# Product

Siker-bet gives NFL fans a pick for a game, home or away, with the chance the model gives it.

## Requirements

- **PROD-1** Every pick shows the winner, the chance in whole percent, and both teams' share.
- **PROD-2** The site says, on every page, that picks are for over-18s and never a guarantee.
- **PROD-3** Any number the site states about the model's accuracy comes from `models/report.json` of the deployed model. Today: 66.7 % on the 2020–2026 test seasons, the same as always picking the betting favorite.
- **PROD-4** The site never claims to beat the bookmakers, and never invents customers, testimonials or track records.
- **PROD-5** Before `/promo`, every "Free pick" link asks for age confirmation. "No" shows a refusal and never reaches the form.
- **PROD-6** Technical detail (features, Elo, injuries) sits in a folded section, never in the first screen of a pick.

## Out of scope

Taking bets, user accounts, payments, odds from named bookmakers, sports other than the NFL.
