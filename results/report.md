# Day-trading strategy research lab: report

_Generated 2026-12-14 16:26 UTC._

## Verdict

**No strategy passed.** Nothing survived the full set of out-of-sample and multiple-testing checks after realistic costs. The bar was not lowered to produce a winner.

| Stage | Configurations |
|---|---|
| Searched in-sample (trials) | 4,238 |
| Passed in-sample gates on >= 2 symbols (entered Phase 4) | 0 |
| Passed Phase 4 (stability, 2x costs, walk-forward) | 0 |
| Passed Phase 5 (DSR, top-5% trim, engine re-check) | 0 |
| Run on the locked holdout (Phase 6) | 0 |
| Passed the holdout | 0 |

Total logged evaluations (N for the Deflated Sharpe Ratio): **12,849**.

## Setup

- Market: Binance spot BTCUSDT, ETHUSDT, SOLUSDT; bars 1m, 5m; 2020-09-01 to 2026-11-30. Session = UTC day; flat by 23:59 UTC.
- Splits: in-sample 2020-09-01..2024-05-31, validation 2024-06-01..2025-08-31, holdout 2025-09-01..2026-11-30 (locked in code until Phase 6).
- Costs per side: taker fee 0.10% + half-spread 0.01% + max(0.02%, 1 tick) slippage; shorts pay 0.02%/day borrow. About 0.26% per round trip.
- Sizing: 1% of equity at risk per trade over the stop distance, max 1x notional. Starting capital $100,000.
- Fills: signal at bar close, fill at next bar open; stop assumed before target inside a bar.
- Gates: {'min_trades': 200, 'min_profit_factor': 1.3, 'min_sharpe': 1.0, 'max_drawdown': 0.2, 'min_wf_positive_frac': 0.6, 'min_symbols': 2, 'min_dsr': 0.95}; neighbour stability >= 80% profitable; 2x cost stress; walk-forward 12m train / 3m test.
- Deflated Sharpe method: `noise` (see LAB_NOTES.md); both versions are reported.
- Holdout pass criteria (pre-registered): {'min_net_pnl': 0.0, 'min_sharpe': 0.5, 'max_drawdown': 0.2, 'min_profit_factor': 1.1}.

## Results by strategy family

![best Sharpe per family](family_best_sharpe.png)

| family     |   configs |   configs_200plus_trades |   best_median_is_sharpe |   best_config_gross |   best_config_cost | share_gross_positive   | share_net_positive   |   configs_is_gates_2plus |
|:-----------|----------:|-------------------------:|------------------------:|--------------------:|-------------------:|:-----------------------|:---------------------|-------------------------:|
| ma_mom     |       515 |                      458 |                    0.55 |              203140 |             163467 | 71%                    | 0%                   |                        0 |
| volspike   |       570 |                      545 |                   -0.15 |              170096 |             213354 | 50%                    | 0%                   |                        0 |
| gap        |       472 |                      113 |                   -0.21 |               28710 |              73188 | 47%                    | 0%                   |                        0 |
| orb        |       467 |                      467 |                   -0.33 |              162837 |             246568 | 79%                    | 0%                   |                        0 |
| tod        |       492 |                      359 |                   -0.97 |              128367 |             256563 | 58%                    | 0%                   |                        0 |
| vwap_mr    |       624 |                      623 |                   -1.2  |               87121 |             219291 | 44%                    | 0%                   |                        0 |
| meanrev    |       563 |                      447 |                   -1.35 |               48043 |             139927 | 57%                    | 0%                   |                        0 |
| vwap_trend |       535 |                      535 |                   -1.37 |               87879 |             329891 | 60%                    | 0%                   |                        0 |

Ranked among configurations with >= 200 in-sample trades on every symbol (fewer trades cannot pass the gates). `best_config_gross` / `best_config_cost`: that configuration's in-sample P&L before costs and its total costs, summed over the 3 symbols. Shares are over all configurations of the family.

## Closest miss (failed the in-sample gates)

Family `ma_mom`, 5m bars, `{"fast": 20, "slow": 200, "vol_min_pct": 0.6, "stop_atr": 3.0, "target_r": 0.0, "hold_min": 720, "direction": "long", "regime": "lowvol", "days": "weekdays"}`: median in-sample Sharpe 0.55 (range -1.15 to 0.79), median profit factor 1.19, worst max drawdown 39.5%; gross $203,140 vs costs $163,467 over 3 symbols. Shown for context only; it is not a candidate.

![equity](equity_curve.png)

![drawdown](drawdown_curve.png)

Chart data: `equity_curves.csv`.

## How this could still be overfit

- **Selection across many trials.** Thousands of configurations were tried. The Deflated Sharpe Ratio corrects for that only approximately. Its `noise` variant assumes trial Sharpes vary only by estimation noise; the literal cross-trial variant is far stricter. Correlated trials make N an overcount, so DSR errs on the strict side.
- **Researcher degrees of freedom outside the log.** Family design, parameter grids, cost model, gates and the DSR variant were chosen by people looking at the in-sample results of the first family (ORB). That choice set is not in N.
- **Regime dependence.** 2020-2026 crypto covers a bubble, a crash and a recovery; edges that exist in one regime can vanish. Three symbols are highly correlated, so 'works on 2 symbols' is weaker evidence than it sounds.
- **Execution model.** Next-open fills with fixed slippage ignore queue position, partial fills, latency and market impact; 1-minute bars hide intrabar order of stop vs target (stop assumed first).
- **The holdout is one sample.** 15 months is short for an intraday Sharpe; passing it once can be luck, and failing it once can be bad luck. Forward paper trading on new data is the next test.

## Lab notes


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
