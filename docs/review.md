# Protocol, review and gate disposition

- **Question:** Which glance reveals the structure of a scene?
- **Pinned synthetic protocol:** 4×4 cells, 6 classes, 60 scenes (20
  development, 40 held out), noise ε=0.15 symmetric channel, cell
  informativeness from `symbol=(class*(1+cell%3)+row+col)%6`. Three policies
  (`saliency`, `center_bias`, `greedy_information_gain`) at glimpse budgets
  K=1..4 with equal 9-pixel patches (9–36 pixel units); MAP report from
  posterior over observed cells only. Separate synthetic fixation-like
  distribution stored in scene data.
- **Gate satisfied locally:** equal pixel budgets; visibility mask audit and
  no-unobserved-cell-access pass on all 480 trials; 40 held-out scenes; separate
  synthetic fixation present; greedy best at K=4; deterministic replay.
- **Findings:** accuracy K=1..4: saliency .325/.300/.300/.850; center bias
  .300/.925/.950/.975; greedy .900/.750/.975/1.000. Primary K=3: greedy .975 vs
  center .950 vs saliency .300. Synthetic fixation KL: saliency 2.847, center
  2.197, greedy 3.450 bits (top-3 overlaps 0/1/0).
- **Out of scope:** real images, saliency benchmark data, human fixation files
  matched to tasks, zoom/revisit/movement cost, learned object detectors.
- **Boundary:** synthetic protocol only; no remote/public/archive action; prior
  receipts preserved; gaze comparison explicitly synthetic.
