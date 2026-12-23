# Results

Primary evidence is shown in [@fig:results], secondary comparison in [@fig:sensitivity] and gate verification in [@fig:checks].

Local exploratory synthetic masked-cell scene pilot for GNN Research Study 26. No remote write or public release occurred.

## Gate checks

- Trial rows **480** across **40** held-out scenes; equal pixel budget all policies: **True**; visibility mask ok: **True**; no unobserved cell accessed: **True**.
- Separate synthetic fixation-like file present: **True**; greedy best at max budget: **True**; primary glimpse budget **3**.

## Recognition accuracy versus glimpse budget (40 unseen scenes)

| Policy | K=1 | K=2 | K=3 | K=4 | Pixel units at K |
|---|---:|---:|---:|---:|---:|
| saliency | 0.325 | 0.300 | 0.300 | 0.850 | 9/18/27/36 |
| center_bias | 0.300 | 0.925 | 0.950 | 0.975 | 9/18/27/36 |
| greedy_information_gain | 0.900 | 0.750 | 0.975 | 1.000 | 9/18/27/36 |

Primary budget K=3 (27 pixel units): saliency **0.300**, center_bias **0.950**, greedy_information_gain **0.975**.

## Synthetic fixation comparison (separate synthetic file, NOT human data)

| Policy | First-glimpse KL (bits) | Top-3 overlap | Predicted first cell |
|---|---:|---:|---:|
| saliency | 2.847 | 0 | 11 |
| center_bias | 2.197 | 1 | 5 |
| greedy_information_gain | 3.450 | 0 | 0 |

## Interpretation boundary

Synthetic 4x4 cell-symbol scenes with hand-constructed saliency/center-bias proxies and a separate synthetic fixation-like distribution; no MIT/Tubingen images, real saliency models or human fixation data were downloaded. Greedy information gain matches the equal-pixel-budget visibility constraints and reaches top recognition at larger budgets, while the fixation comparison is only a synthetic gaze-distribution check; no human gaze or real-image claim follows.
