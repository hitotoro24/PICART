# Deep-tree Hessian estimation at millions of points

The tree is fitted with scikit-learn's `DecisionTreeRegressor`. The Hessian is recovered with
Algorithm 1 of the manuscript: every internal node gives a slope gamma_A and an effective location
z^A; every two nodes that split the same axis s give one row (z^B - z^A) of V_s and one value
(gamma_B - gamma_A) of y_s; row s of the Hessian is the least-squares solution of V_s q = y_s when
V_s has full rank; the matrix is symmetrized if every row is identified.

## Files

- `deep_tree_hessian.html`: the notebook, readable in any browser (maths rendered, no internet needed).
- `deep_tree_hessian.ipynb`: the same notebook for VS Code / Jupyter. Needs numpy, matplotlib, scikit-learn, psutil.
- `deep_tree_hessian.py`: the functions the notebook uses.
  - `fit_tree`: fit the sklearn tree; read split axis, threshold, node mean and bounds of every node
  - `cut`: the same tree stopped at a smaller depth (equal to fitting with that `max_depth`)
  - `leaves`, `internal_nodes`
  - `slope`: gamma_A from the two child means
  - `effective_location`: z^A, (l + t + u)/3 on the split axis, (l + u)/2 on every other axis
  - `row_system`: V_s and y_s from every same-axis pair
  - `estimate_hessian`: rank check, least squares per row, symmetrization
- `test_and_run.py`: checks (cut equals a `max_depth` fit; exact box means give the exact Hessian); output in `results.txt`.
- `chatgpt_prompt.md`: prompt with the result tables for the theory discussion.
- `make_nb.py`: rebuilds the notebook from `deep_tree_hessian.py`. `inline_mathjax.py` makes the HTML self-contained.

## Notebook layout

0. Setup
1. The correction term in 2D, checked on one box
2. The fitted tree at n = 2,000,000, depths 4 to 12
3. Time and memory of the fit; node means
4. Algorithm 1: one pair step by step, one whole row system, the Appendix B steps as special pairs
5. Estimated Hessian against the true Hessian
6. H1: correction term and depth
7. H2: more points
8. H3: deeper tree, narrower boxes
9. Conclusions (Tony's), Appendix A (algorithms), Appendix B (earlier 2D pseudocode)

Run: `python test_and_run.py 2000000`

## Dec 3 to-dos: `dec3_nonquadratic_hessian.ipynb` / `.html`

A skeleton for Tony to fill in: text, algorithm boxes and the time/space check (Section 1, with measurements
from Dec 6) are written; code cells and conclusions are empty. Appendix A and B are copied unchanged from
the Nov 25 notebook. Rebuild: `python make_dec3_nb.py`, then
`jupyter nbconvert --to html dec3_nonquadratic_hessian.ipynb` and
`python inline_mathjax.py tex-svg.js dec3_nonquadratic_hessian.html` (the second argument is new; without it the
script still works on `deep_tree_hessian.html`).
