# Pre-Departure Flight Delay Lab

Would the same prediction have been possible before departure? Evaluate a delay model using only information available at that point.

## Run locally

Use Python 3.12 and the standard library. Run from this directory. 

    python3.12 -B f03.py serve-historical --demo --port 0

Open the printed loopback URL and stop with Ctrl+C.

## Demonstration

Inspect the fictional archived-delay example and compare chronological windows. No live traveler-facing prediction.

## Evaluate probabilities without grading on leaked features

The historical path projects available pre-departure information into chronological train/evaluation windows, keeping cancellations and diversions out of the binary arrival-delay score without hiding their counts. Later outcomes are labels, not inputs the model would have early. Raw scores and recalibrated probabilities are compared using distinct questions: Brier loss assesses probability error; average precision assesses ranking in the positive class. Better average calibration need not improve route-direction behavior.

In the reviewed September 2026 BTS cohort, 6,798 rows across 12 directions left 6,726 eligible flights after 42 cancellations and 30 diversions; four holdouts used 3,630 eligible labels. Calibration slightly improved pooled Brier loss but lowered average precision and worsened the reverse DEN-to-ORD result. That is a reason to inspect both dimensions and disaggregated results rather than declare a pooled winner. An independent future-period, route-stratified review is still needed for a stronger claim.

**Reproduce:** With Python 3.12 run `python3.12 -B f03.py serve-historical --demo --port 0`, use the fictional directional demo, compare chronological windows and raw/calibrated values, and check the exclusion counts. Stop with Ctrl+C. The released BTS archive is a separate documented historical input, not bundled and not a live flight service.

## Checkout map

- [f03.py](f03.py)

## Case study

[Portfolio case index](https://opposite-pudding-f4d.notion.site/Will-Patel-Projects-Life-Selected-Cases-43d98b9d1809817ba545c5c5d28013b0)

## Sources and redistribution

Portfolio demonstration. Copyright remains with the author; no public reuse license has been granted. See source notices for third-party data.
