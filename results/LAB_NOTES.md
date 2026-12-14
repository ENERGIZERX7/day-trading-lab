# Lab notes (append-only)

- 2026-12-14: First ORB search (285 configs) ran with a bug: Parquet timestamps load at ms
  resolution and the engine derived session ids assuming ns, so all bars fell into one
  "session"; flat-by-close and bad-day exclusion were not enforced. Those results were
  discarded (trial DB deleted) and the identical search re-run after the fix. A new test
  (test_session_ids_match_calendar + calendar-based flat-by-close check) guards it.
  Nothing from the buggy run informed any parameter or gate choice.
