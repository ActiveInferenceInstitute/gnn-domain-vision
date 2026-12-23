# Abstract

**Context.** Visual search and scene construction: which glance reveals the structure of a scene? This study addresses **Which glance reveals the structure of a scene?** within the Active Inference Institute GNN program, field: Perception.

**Approach.** - Pinned synthetic 4×4 cell-symbol scenes, 6 classes, 60 scenes (20
  development, 40 held-out/unseen), deterministic noise channel: each cell
  reveals a class-dependent symbol corrupted uniformly to another symbol with
  probability 0.15; cells differ in informativeness (bijective / pair / triple
  partitions).
- Three equal-budget glance policies, each glimpse reveals one 3×3 cell patch
  (**9 pixel units**); budgets K=1–4 (9/18/27/36 pixel units):
  - `saliency`: synthetic hand-constructed saliency order.
  - `center_bias`: center-out cell order.
  - `greedy_information_gain`: chooses the unobserved cell maximizing expected
    entropy reduction over the 6-class posterior; MAP report.
- Strict visibility audit: only chosen cells enter observations, `accessed`
  cells equal chosen cells, posterior uses exactly observed cells.
- Separate synthetic fixation-like distribution (NOT human data) for a gaze
  comparison via KL and top-3 overlap; real fixation benchmark out of scope.
- 7 tests, 5 evidence files (protocol, scene data, trial results, analysis,
  report), deterministic replay manifest.

**Findings.** - **Gate passes:** 480 trial rows over 40 held-out scenes; equal pixel budgets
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

**Scope.** Synthetic 4×4 cell-symbol scenes, hand-constructed saliency/center-bias proxies
and a synthetic fixation-like distribution; **no MIT/Tübingen saliency benchmark
images, real images or human fixations were downloaded**. The fixation
comparison is not a human-gaze test; no real-image recognition or gaze claim
follows. See docs/review.md (`docs/review.md`).

**Outlook.** The verified pilot and manuscript provide a reproducible baseline for follow-up analyses under the stated gate and release boundary. See [@fig:design], [@fig:results], [@fig:sensitivity] and [@fig:checks].

**Keywords:** perception; paired simulation; evidence registry; reproducibility
