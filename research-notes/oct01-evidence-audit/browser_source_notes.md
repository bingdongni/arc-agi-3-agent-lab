# Browser source observations

## Kaggle competition medals

- Source: https://www.kaggle.com/progression/competitions
- Observed at: 2026-10-01T15:29:11.794Z
- Method: read-only browser; Competitions tab; rendered medal table.
- Plain HTTP collection in `evidence/progression.json` yielded only a page title and is not evidence for the formula.

Verbatim rendered text:

> Competition medals are awarded for top competition results. The number of medals awarded per competition varies depending on the size of the competition. Percentage calculations are rounded down. For example, a competition with 9 teams will not award any gold medals.

| Medal | 0 - 99 teams | 100 - 249 teams | 250 - 999 teams | 1000+ teams |
|---|---|---|---|---|
| Bronze | Top 40% | Top 40% | Top 100 | Top 10% |
| Silver | Top 20% | Top 20% | Top 50 | Top 5% |
| Gold | Top 10% | Top 10 | Top 10 + 0.2% | Top 10 + 0.2% |

> (Top 10 + 0.2%) means that an extra gold medal will be awarded for every 500 additional teams in the competition. For example, a competition with 500 teams will award gold medals to the top 11 teams and a competition with 5000 teams will award gold medals to the top 20 teams.

## ARC-AGI-3 current overview

- Source: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3
- Observed immediately after the medal page, on 2026-10-01 UTC.
- Rendered participation: 15,813 Entrants; 3,869 Participants; **3,540 Teams**; 41,521 Submissions.
- The page explicitly says **Awards Points & Medals**.
- Final submission deadline tooltip: **Tue Nov 03 2026 07:59:00 GMT+0800**.
- Entry and team merger dates: October 26, 2026, 23:59 UTC.
- CPU and GPU notebooks: <= 9 hours; Internet disabled; automatically generated submission file.
- Upgraded accelerators section: RTX 6000; machine `g4-standard-48`; reserved for ARC-AGI-3; Internet disabled.

These observations do not identify the final number of eligible teams or the eventual gold score threshold.
