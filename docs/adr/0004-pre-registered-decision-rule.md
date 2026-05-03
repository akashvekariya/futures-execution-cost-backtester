# ADR 0004: Pre-register the decision and parse it from the document

- Status: accepted
- Context: with a grid, several fill models and many metrics, it is easy to pick the
  combination that tells the story you wanted. Thresholds written into code after the
  results are seen are invisible in review.
- Decision: `docs/decision-rule.md` was committed before any strategy code existed. It
  fixes the seed, the grids, each strategy's execution style, the validation protocol
  and the keep / rework / retire thresholds, in a YAML block that `edgecosts report`
  parses. Development used a different seed (1234); the registered seed was run once.
  Any later change that could move the numbers is listed in the report under deviations.
- Consequences: the verdicts can be uncomfortable (a pooled-trial DSR is conservative)
  and they stand anyway. Changing the rule means a new version of the document, with its
  own commit, and a fresh run.
