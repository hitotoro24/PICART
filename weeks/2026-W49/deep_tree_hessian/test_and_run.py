"""Check 1: cut(tree, D) equals a tree fitted with max_depth=D.
Check 2: exact box means in every node -> Algorithm 1 returns Q exactly.
Check 3: with the fitted node means: nodes, pairs, rank per axis and the estimate, by depth.
Usage: python test_and_run.py 2000000"""
import sys, time
import numpy as np
from deep_tree_hessian import fit_tree, cut, leaves, estimate_hessian

Q = np.array([[4.0, 1.5], [1.5, 3.0]]); b = np.array([-1.0, 2.0]); c = 0.7
f = lambda X: c + X @ b + 0.5 * np.einsum("ni,ij,nj->n", X, Q, X)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
rng = np.random.default_rng(0)
X = rng.uniform(size=(n, 2)); y = f(X) + 0.01 * rng.normal(size=n)
t0 = time.time(); deep = fit_tree(X, y, 12); print(f"n={n:,}: fit to depth 12 in {time.time()-t0:.1f}s")

direct = fit_tree(X, y, 6); shallow = cut(deep, 6)
a = sorted((direct["path"][t], round(direct["ybar"][t], 12)) for t in leaves(direct))
b_ = sorted((shallow["path"][t], round(shallow["ybar"][t], 12)) for t in leaves(shallow))
assert a == b_, "cut(tree, 6) differs from a tree fitted with max_depth=6"
print("cut(tree, 6) matches max_depth=6 fit:", len(a), "leaves")

print("\n  D  (nodes, pairs, rank) x1        (nodes, pairs, rank) x2        exact means: max|Q_rows-Q|   data: Q_hat [11 12 21 22]   seconds")
for D in (2, 4, 6, 8, 10, 12):
    tree = cut(deep, D)
    exact = f((tree["lo"] + tree["hi"]) / 2) + ((tree["hi"] - tree["lo"]) ** 2 @ np.diag(Q)) / 24
    _, rows_exact, info = estimate_hessian(tree, ybar=exact)
    err = np.nanmax(np.abs(rows_exact - Q)) if np.isfinite(rows_exact).any() else np.nan
    assert not err > 1e-6
    t0 = time.time(); Q_hat, rows, info = estimate_hessian(tree); sec = time.time() - t0
    shown = np.round(Q_hat.ravel(), 3) if Q_hat is not None else "not identified"
    print(f"{D:3d}  {str(info[0]):28s}  {str(info[1]):28s}  {err:10.1e}   {shown}   {sec:.2f}")
