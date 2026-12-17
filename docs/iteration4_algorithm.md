# Iteration 4 algorithm and protocol

The target is a single, flat physical English paper document. The detector is
limited to classical CV. A0, A7, A8-Q, and A8-R retain their historical inference
paths and configurations. A9 reads the A8-R candidate set without changing the A8
boundary score. A9-D keeps A8-R's candidate generation and stopping behavior.
A9-S may run one extra recovery pass, capped at Lab and ranked contours, when the
selected candidate has weak but nonzero interior evidence. A9-E has the same A9-S
policy but computes both Lab polarity masks from one Lab channel. Its masks were
verified byte-identical to separate computations.

## Separate scores and decisions

`Q_b` is the frozen A8 boundary score. `Q_d` is computed from an at-most-320-pixel
preliminary warp for at most the top three boundary-ranked candidates in each pass.
It combines text-like connected-component count, the number of occupied horizontal
bands, and foreground occupancy. Both light and dark mark polarities are inspected.
It is an interpretable heuristic, not OCR, a classifier, or a probability. Its
maximum is one. Components and bands can also occur on screens, packaging, and
texture; Q_d does not establish semantic document identity.

A candidate is eligible for automatic acceptance at the initial engineering
thresholds `Q_b >= 0.50` and `Q_d >= 0.35`. A9-D ranks by `0.65 Q_b + 0.35 Q_d`.
A9-S starts from the A8-R incumbent and only replaces it with an eligible
challenger exceeding the combined score by 0.08. If the incumbent has document
score in `[0.10, 0.35)`, A9-S may run one extra bounded recovery pass. A score
below 0.10 skips that expensive pass and requires review. With no candidate the
decision is `REJECT`; with a valid but insufficiently supported candidate it is
`REVIEW_REQUIRED`; only `ACCEPT` proceeds to rectification. Blank or sparse real
documents may require review. Review is counted as an automatic failure in all
reported success rates.

The initial thresholds were not calibrated on real negative images because none
were available. Development images guided the feature design; validation was used
to inspect variant behavior. The A9 configuration was copied to `final_a9.yaml`
before the historical test run. The historical test was observed in earlier work
and is descriptive, not an independent external test. No parameter was selected
using historical or external results.

## Timing and evidence scope

The per-image evaluation records detector time, document evidence time, overall
scan time, candidate count, preliminary warp count, review status, and IoU.
Timing starts from a decoded image and excludes file I/O. Paired video-cluster
bootstrap is used for uncertainty. The cProfile report is a relative function-cost
diagnostic and includes profiling overhead; it is not a latency benchmark.

The candidate oracle in `results/iteration4/diagnosis/` uses ground truth only
after detector inference. It must never be used to select a candidate at runtime.
The validation risk-coverage CSV is a post hoc positive-only filter and cannot
estimate real negative false-positive risk.
