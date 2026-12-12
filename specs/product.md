# Product

Siker-bet gives NFL fans a pick for a game, home or away, with the chance the model gives it.

## Requirements

- **PROD-1** Every pick shows the winner, the chance in whole percent, and both teams' share.
- **PROD-2** The site says, on every page, that picks are for over-18s and never a guarantee.
- **PROD-3** Every number the site states about the model (accuracy, baselines, test seasons, model name, training dates) is rendered from `models/report.json` and the bundle of the deployed release, never typed into a template.
- **PROD-4** The site never claims to beat the bookmakers, and never invents customers, testimonials or track records.
- **PROD-5** Before `/promo`, every "Free pick" link asks for age confirmation. "No" shows a refusal and never reaches the form.
- **PROD-6** Technical detail (features, Elo, injuries) sits in a folded section, never in the first screen of a pick.
- **PROD-7** Every page links jugarbien.es (the Spanish regulator's help service) and says the site is not affiliated with the NFL or its teams. The age dialog's refusal links jugarbien.es too.

## Out of scope

Taking bets, user accounts, payments, odds from named bookmakers, sports other than the NFL.
