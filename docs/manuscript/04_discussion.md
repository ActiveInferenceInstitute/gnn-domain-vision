# Discussion

## What the evidence supports

- **Gate passes:** 480 trial rows over 40 held-out scenes; equal pixel budgets
  verified for all policies; visibility mask audit passes; no unobserved cell
  accessed; separate synthetic fixation file present; greedy reaches top
  accuracy at max budget.
- **Recognition accuracy versus glimpses (40 unseen scenes):**
  - `saliency`: 0.325 / 0.300 / 0.300 / 0.850 (K=1..4)
  - `center_bias`: 0.300 / 0.925 / 0.950 / 0.975
  - `greedy_information_gain`: **0.900 / 0.750 / 0.975 / 1.000**
  - Primary K=3 (27 pixel units): greedy **0.975**, center bias 0.950,
    saliency 0.300. Greedy has the strongest first glance and reaches 1.000 at
    K=4; center bias is a surprisingly strong second baseline in this fixture,
    and greedy dips at K=2 due to noisy-channel tie interactions.
- **Synthetic fixation comparison (not human):** first-glimpse KL saliency
  2.847, center 2.197, greedy 3.450 bits; top-3 overlap 0, 1, 0 respectively.
- Full tables: evidence/report.md (`evidence/report.md`), analysis.json (`evidence/analysis.json`).

The comparison is bounded by the recorded gate and release boundary: Publish scan paths with per-glimpse posterior changes. Prior active vision work is substantial. The contribution is a controlled comparison of task success and human gaze under identical visibility constraints.

## Relation to prior work and program context

The anchors recorded for this study @anchor26x1; @anchor26x2 provide the domain framing; methodological and provenance practice follows [@morris2019simulation; @nosek2018preregistration; @gnnsoftware; @ontologyvfive; @fepsoftware]. The pilot does not claim empirical or field validation beyond its synthetic or constructed fixtures.

## Threats to validity and limitations

Synthetic 4×4 cell-symbol scenes, hand-constructed saliency/center-bias proxies
and a synthetic fixation-like distribution; **no MIT/Tübingen saliency benchmark
images, real images or human fixations were downloaded**. The fixation
comparison is not a human-gaze test; no real-image recognition or gaze claim
follows. See docs/review.md (`docs/review.md`).

## Implications and next tests

The study's scale path is: Build from a masked array to objects in scenes and sequential tasks. Replace static binary occupancy with uncertain scene structure, partial visibility and a moving field of view. Next tests should preserve the committed gate, separate synthetic fixtures from empirical data, and evaluate acquisition, inference or policy alternatives under matched budgets.

## Conclusion

Visual search and scene construction is a verified, reproducible local study. Its headline results, gate checks and limitations are recorded in the committed evidence and summarized in the results; empirical and deployment claims remain outside this pilot unless independently validated.
