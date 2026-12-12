# Specs

Siker-bet is built spec first: a change starts here, then gets a test, then code.
Every requirement has an ID. The test that checks it names the ID in its docstring,
so `grep -rn "MODEL-3" tests/` finds the proof.

| Spec | Covers |
| --- | --- |
| [product.md](product.md) | What the site does and what it never claims |
| [data.md](data.md) | Sources, the pre-kickoff rule, every feature |
| [model.md](model.md) | The model, how it is judged, when it may ship |
| [app.md](app.md) | Pages, the form, the pick, errors |
| [ops.md](ops.md) | Retraining, weekly data, deploys |

## Changing a spec

1. Edit the spec and its ID's wording. New requirement, new ID; never reuse one.
2. Write or change the test that names the ID. It should fail.
3. Change the code until it passes.
4. One pull request holds all three.

A requirement without a test is marked *(untested: why)* and is a debt, not a feature.
