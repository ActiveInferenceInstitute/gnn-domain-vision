# Visual search and scene construction: which glance reveals the structure of a scene?

[Read the paper](paper/gnn-domain-vision.pdf) · [Manuscript source](docs/manuscript/) · [Reproduce the work](docs/release.md) · [Evidence](evidence/) · [Source release v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-vision/tree/v2026.12.23)

Daniel Ari Friedman · Active Inference Institute · [daniel@activeinference.institute](mailto:daniel@activeinference.institute)

**Preprint** · [DOI 10.5281/zenodo.25580573](https://doi.org/10.5281/zenodo.25580573) · [Concept DOI 10.5281/zenodo.25580572](https://doi.org/10.5281/zenodo.25580572) · [Zenodo record 25580573](https://zenodo.org/records/25580573) · [alphaXiv AI Track discussion](https://www.alphaxiv.org/abs/2612.visual-search-scene-structure) · [Source release v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-vision/releases/tag/v2026.12.23) · [Offline HTML](paper/gnn-domain-vision.html) · [Source on main](https://github.com/ActiveInferenceInstitute/gnn-domain-vision/tree/main)

**Status: published research preprint; DOI [10.5281/zenodo.25580573](https://doi.org/10.5281/zenodo.25580573) · Source release [v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-vision/tree/v2026.12.23).** Publication-ready manuscript for Visual search and scene construction in the Active Inference Institute GNN domain series, with the verified pilot code, pinned evidence, tests, historical receipt, six-chapter manuscript and tracked PDF, HTML and offline receipt.

## Question

Which glance reveals the structure of a scene?

## Findings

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

## Reproduce

```sh
PYTHON=python3.15 sh run.sh check
PYTHON=python3.14 sh run.sh check
PYTHON=python3.15 sh run.sh evidence
PYTHON=python3.15 sh run.sh paper   # requires TEMPLATE_ROOT pinned Template checkout
```

`sh run.sh check` runs the pilot tests plus publication checks. `sh run.sh evidence` verifies the committed evidence manifest and source hashes. The tracked artifacts are `paper/gnn-domain-vision.pdf`, `paper/gnn-domain-vision.html` and `paper/receipt.json`.

## Scope and boundary

Publish scan paths with per-glimpse posterior changes. Prior active vision work is substantial. The contribution is a controlled comparison of task success and human gaze under identical visibility constraints.

See `docs/review.md` and `docs/claims.md` for limitations and claim provenance. Data and software provenance follow citation and FAIR-data practice.
