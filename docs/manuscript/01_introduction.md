# Introduction

Publish scan paths with per-glimpse posterior changes. Prior active vision work is substantial. The contribution is a controlled comparison of task success and human gaze under identical visibility constraints.

This paper reports **Visual search and scene construction** in the GNN program's Adaptive sensing track at stage `Explore`. The motivating question is: **Which glance reveals the structure of a scene?** The study tests the comparison "Compare saliency, center bias and greedy information gain with equal pixel budgets. Score recognition versus glimpses on unseen scenes. Use human fixations separately to test predicted gaze distributions." in a bounded local design.

**Research questions and contributions.** The pilot builds: - Pinned synthetic 4×4 cell-symbol scenes, 6 classes, 60 scenes (20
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
  report), deterministic replay manifest. It retains all local evidence and reports limitations and release boundaries explicitly.

## Relation to prior work

The study is anchored in the sources recorded with the proposal @anchor26x1; @anchor26x2 and follows simulation-study, preregistration, FAIR-data and software-citation practice [@morris2019simulation; @nosek2018preregistration; @gnnsoftware; @ontologyvfive; @fepsoftware]. These sources provide domain context and methodological discipline; they do not validate the synthetic pilot or imply field performance.

## Design at a glance

The study design is summarized in [@fig:design].

| Element | Choice |
|:---|:---|
| Question | Which glance reveals the structure of a scene? |
| Field / program | Perception / Adaptive sensing |
| Mechanism | Infer object identity, location and task context from local image patches. Fixate, zoom, revisit or report. Balance accurate recognition against viewing time and movement cost. |
| Comparison | Compare saliency, center bias and greedy information gain with equal pixel budgets. Score recognition versus glimpses on unseen scenes. Use human fixations separately to test predicted gaze distributions. |
| Data | Pinned images, task labels, permitted held-out scene IDs and exact visibility masks. Use a distinct fixation file for a gaze comparison. |

The remainder describes the protocol and methods (Section 2), reports the committed results (Section 3), discusses validity boundaries and next tests (Section 4), and records reproduction and claim provenance (Section 5).
