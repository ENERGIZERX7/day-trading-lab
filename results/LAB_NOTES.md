# Lab notes (append-only)

- 2026-12-14: First ORB search (285 configs) ran with a bug: Parquet timestamps load at ms
  resolution and the engine derived session ids assuming ns, so all bars fell into one
  "session"; flat-by-close and bad-day exclusion were not enforced. Those results were
  discarded (trial DB deleted) and the identical search re-run after the fix. A new test
  (test_session_ids_match_calendar + calendar-based flat-by-close check) guards it.
  Nothing from the buggy run informed any parameter or gate choice.
- 2026-12-14: DSR hurdle. Literal cross-trial Sharpe variance gave SR0 ~ 9 (annualised)
  because trial Sharpes are spread mostly by cost drag, not luck. With the user's approval
  (before the main search, after only the ORB family had been searched, with no candidate
  near any gate) switched to DSR_METHOD="noise": Var[SR] = 1/(T-1), N = all logged trials.
  Both versions are computed and reported for every finalist.
- 2026-12-14: Metric bug. When a short gapped far enough to push equity below zero, the
  daily-return Sharpe became NaN and was reported as 0 instead of a terrible score. Fixed
  (ruined accounts now score Sharpe -10; test_ruined_account_scores_worst). 2,631 logged
  evaluations were corrected in place (all were losing >=100%, none near any gate, so no
  pass/fail outcome changed). Because the TPE objective had seen those as Sharpe ~0, the
  remaining ~1,000 configurations of the 5,000 budget were spent on fresh TPE studies
  ("-v2") seeded from the corrected trial log. Everything stays in N.
