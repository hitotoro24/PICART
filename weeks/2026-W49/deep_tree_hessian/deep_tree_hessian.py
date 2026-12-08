"""Algorithm 1: Hessian recovery from the node means of a fitted CART tree
(scikit-learn DecisionTreeRegressor).

Every internal node A gives a slope gamma_A and an effective location z^A.
Every two nodes that split the same variable s give one equation (z^B - z^A) . q_s = gamma_B - gamma_A,
where q_s is row s of the Hessian.
"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor


def fit_tree(X, y, D, seed=0):
    """Fit a CART regression tree of maximum depth D and read out what the estimator needs."""
    model = DecisionTreeRegressor(max_depth=D, random_state=seed).fit(X, y)
    t = model.tree_
    tree = {
        "left": t.children_left, "right": t.children_right,      # -1 for a leaf
        "var": t.feature, "tau": t.threshold,                    # split variable and threshold
        "ybar": t.value[:, 0, 0],                                # node mean of y
        "n": t.n_node_samples,                                   # points in the node
    }
    n_nodes = t.node_count
    tree["lo"], tree["hi"] = np.zeros((n_nodes, X.shape[1])), np.ones((n_nodes, X.shape[1]))
    tree["path"], tree["depth"] = [""] * n_nodes, np.zeros(n_nodes, dtype=int)
    tree["path"][0] = "root"
    for node in range(n_nodes):                                  # sklearn numbers parents before children
        if tree["left"][node] == -1:
            continue
        j, L, R = tree["var"][node], tree["left"][node], tree["right"][node]
        for child, letter in ((L, "L"), (R, "R")):
            tree["lo"][child], tree["hi"][child] = tree["lo"][node], tree["hi"][node]
            tree["depth"][child] = tree["depth"][node] + 1
            tree["path"][child] = (tree["path"][node] if node else "") + letter
        tree["hi"][L, j] = tree["lo"][R, j] = tree["tau"][node]  # left child: x_j <= tau
    return tree


def cut(tree, D):
    """The same tree stopped at depth D: every node at depth D becomes a leaf. Because CART grows
    greedily from the top, this equals the tree sklearn fits with max_depth=D on the same data."""
    shallow = dict(tree)
    stop = tree["depth"] >= D
    shallow["left"] = np.where(stop, -1, tree["left"])
    shallow["right"] = np.where(stop, -1, tree["right"])
    return shallow


def is_leaf(tree, node):
    return tree["left"][node] == -1


def leaves(tree):
    """Leaf nodes that are part of the tree (after a cut, deeper nodes are ignored)."""
    out, stack = [], [0]
    while stack:
        node = stack.pop()
        if is_leaf(tree, node):
            out.append(node)
        else:
            stack += [tree["right"][node], tree["left"][node]]
    return out


def internal_nodes(tree):
    """Every node of the tree that is split (root first, left subtree before right subtree)."""
    out, stack = [], [0]
    while stack:
        A = stack.pop()
        if not is_leaf(tree, A):
            out.append(A)
            stack += [tree["right"][A], tree["left"][A]]
    return out


def slope(tree, A, ybar=None):
    """gamma_A = (mu_R - mu_L) / ((u_s - l_s) / 2): the slope along the split axis s of node A."""
    ybar = tree["ybar"] if ybar is None else ybar
    s = tree["var"][A]
    mu_L = ybar[tree["left"][A]]                 # mean of y in the left child
    mu_R = ybar[tree["right"][A]]                # mean of y in the right child
    l = tree["lo"][A, s]
    u = tree["hi"][A, s]
    return (mu_R - mu_L) / ((u - l) / 2)


def effective_location(tree, A, use_correction=True):
    """z^A, one number per axis: where the slope gamma_A sits.
    On the split axis s:  (l_s + t + u_s) / 3
    On every other axis:  (l_k + u_k) / 2       (the box centre)
    use_correction=False puts (l_s + 2 t + u_s) / 4 on the split axis instead: midway between the
    two child centres, which is what you get if a node mean is treated as f at the box centre."""
    s = tree["var"][A]
    t = tree["tau"][A]
    l = tree["lo"][A]
    u = tree["hi"][A]
    z = (l + u) / 2
    if use_correction:
        z[s] = (l[s] + t + u[s]) / 3
    else:
        z[s] = (l[s] + 2 * t + u[s]) / 4
    return z


def row_system(tree, s, ybar=None, use_correction=True):
    """V_s and y_s: one row for every pair A, B of internal nodes that both split axis s.
    Row of V_s:  z^B - z^A.     Entry of y_s:  gamma_B - gamma_A."""
    d = tree["lo"].shape[1]
    nodes = [A for A in internal_nodes(tree) if tree["var"][A] == s]
    Z = np.array([effective_location(tree, A, use_correction) for A in nodes]).reshape(-1, d)
    gamma = np.array([slope(tree, A, ybar) for A in nodes])
    first, second = np.triu_indices(len(nodes), k=1)             # every pair once: A = nodes[first], B = nodes[second]
    V = Z[second] - Z[first]
    y = gamma[second] - gamma[first]
    return V, y, nodes


def estimate_hessian(tree, ybar=None, use_correction=True):
    """Returns Q_hat (symmetrized, or None if a row is unidentified), Q_rows (row s = least-squares
    solution of V_s q = y_s, or nan), and for each axis (nodes, pairs, rank)."""
    d = tree["lo"].shape[1]
    Q_rows = np.full((d, d), np.nan)
    info = []
    for s in range(d):
        V, y, nodes = row_system(tree, s, ybar, use_correction)
        rank = np.linalg.matrix_rank(V) if len(V) else 0
        if rank == d:
            Q_rows[s] = np.linalg.lstsq(V, y, rcond=None)[0]
        info.append((len(nodes), len(V), int(rank)))
    if np.isnan(Q_rows).any():
        Q_hat = None
    else:
        Q_hat = (Q_rows + Q_rows.T) / 2
    return Q_hat, Q_rows, info
