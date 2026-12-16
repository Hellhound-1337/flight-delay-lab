# Pre-Departure Flight Delay Lab

A delay model gave slightly better probabilities overall and a worse ranking of delayed flights. Which measure matters depends on the decision at the gate.

## Try the local example

From the repository root, use Python 3.12 and its standard library.

```sh
python3.12 -B f03.py serve-historical --demo --port 0
```

Open the local URL printed in the terminal. Use the fictional directional example. Compare the raw and calibrated probabilities across chronological windows. Check how many flights were excluded. The model uses pre-departure inputs and reserves the actual arrival outcome for scoring. Stop the server with Ctrl+C.

## What the comparison shows

A separate September 2026 BTS study covered 6,798 rows across 12 directions. Removing 42 cancellations and 30 diversions left 6,726 eligible flights. Four holdouts used 3,630 labels. Calibration reduced pooled Brier loss slightly but lowered average precision and worsened the Denver to Chicago O’Hare result. The historical archive is separate from the demo. No live flight guidance is provided.

## Command-line check

```sh
python3.12 -B f03.py --output example
```

Use a new directory. Inspect example/report.html and example/report.json for a separate synthetic classification run.

[Entry point](f03.py) · [Private case study](https://app.notion.com/p/43298b9d1809810ea222f446c9ddfe5e)

## Sources and redistribution

Private review snapshot; no public distribution license is granted here.
