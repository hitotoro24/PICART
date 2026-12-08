"""Builds deep_tree_hessian.ipynb from deep_tree_hessian.py. Run: python make_nb.py"""
import nbformat as nbf

src = open("deep_tree_hessian.py").read()
body = src.split('"""', 2)[2].strip()
parts = body.split("\n\n\n")
FN = {p.split("(")[0].replace("def ", "").strip(): p for p in parts[1:]}
nb = nbf.v4.new_notebook()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

ALG_TREE = r"""$$
\begin{array}{l}
\textbf{The fitted tree}\quad(\text{input: } n \text{ points } (x_i, y_i),\ \text{maximum depth } D)\\[2pt]
\texttt{DecisionTreeRegressor(max\_depth=}D\texttt{).fit(X, y)}\qquad\text{(scikit-learn; it does the next three lines)}\\[2pt]
\quad\textbf{for } \text{each node } A \text{ with depth} < D,\ \text{from the root down:}\\
\quad\quad (s_A,t_A) \leftarrow \text{the variable and threshold that most reduce the squared error of } y\\
\quad\quad AL \leftarrow \text{points of } A \text{ with } x_{s_A}\le t_A,\qquad AR \leftarrow \text{points of } A \text{ with } x_{s_A}>t_A\\[4pt]
\text{read from the fitted tree, for every node } A:\quad s_A,\ t_A,\ \text{number of points},\ \text{mean of } y\\[2pt]
\text{bounds: } \ell^{\text{root}}=(0,0),\ u^{\text{root}}=(1,1);\qquad u^{AL}_{s_A} \leftarrow t_A,\qquad \ell^{AR}_{s_A} \leftarrow t_A,\qquad\text{all other bounds copied from } A
\end{array}
$$"""

ALG_HESS = r"""$$
\begin{array}{l}
\textbf{Algorithm 1: Hessian recovery from CART node means}\\[4pt]
\textbf{for } \text{each internal node } A \text{ of the fitted tree:}\\
\quad \text{read the split axis } s_A,\ \text{the fitted threshold } t_A,\ \text{the bounds } \ell^A, u^A,\ \text{and the child means } \mu_L^A, \mu_R^A\\[6pt]
\quad \gamma_A \leftarrow \dfrac{\mu_R^A-\mu_L^A}{\bigl(u^A_{s_A}-\ell^A_{s_A}\bigr)/2}
      \qquad\text{(slope along the split axis)}\\[12pt]
\quad \boxed{\ z^A_k \leftarrow \begin{cases}(\ell^A_k+t_A+u^A_k)/3, & k=s_A\\[2pt] (\ell^A_k+u^A_k)/2, & k\ne s_A\end{cases}\ }
      \qquad\textbf{(effective location of that slope, one number per axis)}\\[16pt]
\textbf{for } s=1,\dots,d:\\
\quad \mathcal N_s \leftarrow \{A:\ s_A=s\}\\
\quad \textbf{for } \text{every distinct pair } A,B\in\mathcal N_s:\\
\quad\quad v \leftarrow z^B-z^A,\qquad \Delta\gamma \leftarrow \gamma_B-\gamma_A\\
\quad\quad \text{append } v^\top \text{ to } V_s \text{ and } \Delta\gamma \text{ to } y_s\\[4pt]
\quad \textbf{if } \operatorname{rank}(V_s)=d:\quad \widetilde q_s \leftarrow \arg\min_q \lVert V_s q-y_s\rVert^2
      \qquad\text{(row } s \text{ of } \widetilde Q)\\
\quad \textbf{else}:\quad \text{row } s \text{ is unidentified (NaN)}\\[6pt]
\textbf{if } \text{every row is identified}:\quad \widehat Q \leftarrow \tfrac12\bigl(\widetilde Q+\widetilde Q^\top\bigr)
\end{array}
$$"""

OLD = """for each internal node N (split var s, threshold tau, extent [l,u]):
    gamma[N]   = (mu_right - mu_left) / ((u[s] - l[s]) / 2)
    m[N][s]    = (l[s] + tau + u[s]) / 3
    m[N][1-s]  = (l[1-s] + u[1-s]) / 2

for s in {0, 1}:                        # diagonal entries
    (A, A') = node splitting s, and its child splitting s
    H[s][s] = (gamma[A'] - gamma[A]) / (m[A'][s] - m[A][s])

(B, T) = the two children of an x2-split, both splitting x1
v = m[T] - m[B]
H[0][1] = (gamma[T] - gamma[B] - v[0] * H[0][0]) / v[1]
H[1][0] = H[0][1]"""

cells = []

# ------------------------------------------------------------------ intro
cells.append(M(r"""# Deep-tree Hessian at millions of points

The tree is fitted with scikit-learn's `DecisionTreeRegressor`. The Hessian is recovered from its node means with Algorithm 1 of the manuscript: every internal node gives a slope and an effective location, every two nodes that split the same variable give one equation, and each row of the Hessian is the least-squares solution of its equations.

## Hypotheses (stated before the experiment)

- **H1.** At large sample sizes the correction term, although only implicit in the node means, compounds as the tree gets deeper.
- **H2.** The more points, the better the estimate.
- **H3.** The error grows as the tree grows, because the box widths keep shrinking.

Sections 6, 7 and 8 print the numbers for H1, H2 and H3. Section 9 has the conclusions.

## What Nathan asked for (from the transcripts)

| Meeting | About the tree and the experiment |
|---|---|
| Nov 16 | Get an actual regression tree involved. Boxes must shrink **and** data must grow. |
| Nov 20 | 2D case, sklearn tree. Make n as big as runs fast. Try several depths. **Average only over the deepest level** (leaf nodes). Show that a node mean converges to f(centre) + correction as n grows. He liked the L/R path names (e.g. `LRL`) and the bucket system. |
| Nov 25 | Find out why the count of estimates is so low at depth 12 (look at the tree). An optional step before that: a hand-made tree with random split variables and midpoint thresholds. About 30 readable lines. |

Algorithm 1 uses **every** internal node of the tree, not only the deepest level.

## Who did what

- **Tony:** the three hypotheses, Algorithm 1 (slope, effective location, same-axis pairs, row systems, rank check, symmetrization), the L/R path names, the choice of sample size and depths, and the conclusions in Section 9.
- **Written with Claude (AI), at Tony's direction:** the code in this notebook, the typeset algorithm boxes and the figures. The wording of Section 9 was tightened with Claude from Tony's own conclusions.

## Notation (as in the manuscript)

| Symbol | Meaning |
|---|---|
| $A,\ B$ | internal (split) nodes, named by their path from the root: `root`, `L`, `R`, `LL`, `LR`, ... |
| $s_A,\ t_A$ | split axis (1 or 2) and fitted threshold of node $A$. Left child: $x_{s_A}\le t_A$ |
| $\ell^A,\ u^A$ | lower and upper bounds of the box of node $A$, one number per axis |
| $\mu_L^A,\ \mu_R^A$ | mean of $y$ in the left and in the right child of $A$ |
| $\gamma_A$ | slope along the split axis: $(\mu_R^A-\mu_L^A)\big/\bigl((u^A_{s_A}-\ell^A_{s_A})/2\bigr)$ |
| $z^A$ | **effective location** of $\gamma_A$: $(\ell+t_A+u)/3$ on the split axis, the box centre $(\ell+u)/2$ on every other axis |
| $\mathcal N_s$ | the internal nodes that split axis $s$ |
| $V_s,\ y_s$ | one row $z^B-z^A$ and one value $\gamma_B-\gamma_A$ for every pair $A,B$ in $\mathcal N_s$ |
| $\widetilde q_s,\ \widetilde Q$ | least-squares solution of $V_s q = y_s$; it is row $s$ of $\widetilde Q$ |
| $\widehat Q$ | $\tfrac12(\widetilde Q+\widetilde Q^\top)$, reported only if every row is identified |"""))

cells.append(M("## 0. Setup\nTest function: $f(x) = c + b^\\top x + \\tfrac12 x^\\top Q x$ with true Hessian $Q = \\begin{pmatrix}4 & 1.5\\\\ 1.5 & 3\\end{pmatrix}$. Inputs uniform on $[0,1]^2$, noise sd 0.01. Same function as the earlier notebooks."))
cells.append(C("import numpy as np" + """
import time, tracemalloc
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

Q = np.array([[4.0, 1.5], [1.5, 3.0]])
b = np.array([-1.0, 2.0])
c = 0.7

def f(X):
    return c + X @ b + 0.5 * np.einsum("ni,ij,nj->n", X, Q, X)

BUCKETS = [(0, 0), (0, 1), (1, 0), (1, 1)]            # (j, k): G splits x_{j+1}, children split x_{k+1}
NAME = {jk: f"H{jk[0]+1}{jk[1]+1}" for jk in BUCKETS}"""))

# ------------------------------------------------------------------ 1 correction
cells.append(M(r"""## 1. The correction term for the 2D case

For a quadratic $f$ and a box with centre $m$ and widths $w_1, w_2$, the mean of $f$ over the box is

$$\bar f_{\text{box}} \;=\; f(m) \;+\; \underbrace{\frac{H_{11}\,w_1^2 + H_{22}\,w_2^2}{24}}_{\text{correction term}}$$

$$
\begin{array}{l}
\textbf{Check on one box}\\[2pt]
\text{box } = [0.2,\,0.6]\times[0.1,\,0.4],\quad m=\text{centre},\quad w=\text{widths}\\
\textbf{for } n = 10^3,\dots,10^7:\\
\quad \text{draw } n \text{ points uniformly in the box, compute } y_i=f(x_i)+\text{noise}\\
\quad \bar y \leftarrow \text{mean of the } y_i \qquad\text{(this is what a tree stores as the node mean)}\\
\quad \text{print } \ \bar y-f(m)\ \text{ next to the correction term}
\end{array}
$$"""))
cells.append(C("""box_lo = np.array([0.2, 0.1])
box_hi = np.array([0.6, 0.4])
centre = (box_lo + box_hi) / 2
w = box_hi - box_lo

f_centre = f(centre[None, :])[0]
correction = (Q[0, 0] * w[0]**2 + Q[1, 1] * w[1]**2) / 24
print(f"f(centre)       = {f_centre:.6f}")
print(f"correction term = {correction:.6f}")
print()
print("  points in box    node mean   node mean - f(centre)   correction term")

rng = np.random.default_rng(0)
for n_box in (1_000, 10_000, 100_000, 1_000_000, 10_000_000):
    points = box_lo + w * rng.uniform(size=(n_box, 2))            # n_box points, uniform in the box
    y_points = f(points) + 0.01 * rng.normal(size=n_box)
    node_mean = y_points.mean()
    print(f"{n_box:15,d}   {node_mean:10.6f}   {node_mean - f_centre:21.6f}   {correction:15.6f}")"""))

# ------------------------------------------------------------------ 2 tree
cells.append(M("## 2. The fitted tree at large sample size\n\n" + ALG_TREE + r"""

`fit_tree` calls scikit-learn and copies out what Algorithm 1 reads: the split axis and threshold of every node, the mean of $y$ in every node, and the bounds $\ell, u$ of every node (scikit-learn does not store the bounds, so they are rebuilt from the thresholds on the way down from the root).

**Why `cut`.** One tree is fitted to depth 12. `cut(tree, D)` is that same tree stopped at depth $D$. Because the tree is grown from the top, it is exactly the tree scikit-learn fits with `max_depth=D` on the same data (checked in the cell below). It only saves fitting the tree again for every depth.

Sizes used here, from the meetings: $n = 2{,}000{,}000$ and depths $D = 4, 6, 8, 10, 12$ (your Nov 25 runs; Nathan's "2 million / 4,000 leaves ≈ 500 points per box")."""))
cells.append(C("""from sklearn.tree import DecisionTreeRegressor

D_MAX = 12                                          # deepest tree fitted

def make_data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 2))
    y = f(X) + 0.01 * rng.normal(size=n)
    return X, y"""))
cells.append(C(FN["fit_tree"] + "\n\n\n" + FN["cut"] + "\n\n\n" + FN["is_leaf"] + "\n\n\n" + FN["leaves"] + "\n\n\n" + FN["internal_nodes"]))
cells.append(C("""n = 2_000_000
X, y = make_data(n, seed=0)

t0 = time.perf_counter()
deep_tree = fit_tree(X, y, D_MAX)
print(f"n = {n:,}: fitted to depth {D_MAX} in {time.perf_counter() - t0:.1f} seconds")

fitted_6 = fit_tree(X, y, 6)
cut_6 = cut(deep_tree, 6)
same = sorted((fitted_6["path"][A], fitted_6["tau"][A]) for A in internal_nodes(fitted_6)) == sorted((cut_6["path"][A], cut_6["tau"][A]) for A in internal_nodes(cut_6))
print("cut(deep_tree, 6) has the same splits as a tree fitted with max_depth=6:", same)
print()
print("depth D   leaves   points per leaf (min / mean / max)   leaf width (smallest / largest)   internal nodes   split x1   split x2")
for D in (4, 6, 8, 10, 12):
    tree = cut(deep_tree, D)
    leaf = leaves(tree)
    counts = tree["n"][leaf]
    widths = (tree["hi"] - tree["lo"])[leaf]
    inner = internal_nodes(tree)
    on_x1 = sum(tree["var"][A] == 0 for A in inner)
    print(f"{D:7d} {len(leaf):8,d}   {counts.min():9,d} / {int(counts.mean()):7,d} / {counts.max():9,d}   {widths.min():16.4f} / {widths.max():.4f} {len(inner):16,d} {on_x1:10,d} {len(inner) - on_x1:10,d}")"""))
cells.append(M("### Picture: the fitted tree at depth 4 and its 16 bins, n = 2,000,000\nNodes are named by their L/R path. Internal nodes are coloured by their split axis (blue: splits $x_1$, orange: splits $x_2$); leaves are white. The right panel shows the 16 leaf bins with the number of points in each. The table below the picture lists, for every internal node, exactly what Algorithm 1 reads."))
cells.append(C('''AXIS_COLOUR = ["#92c5de", "#f4a582"]                             # splits x1, splits x2

def draw_tree_and_bins(tree):
    D = int(tree["depth"][leaves(tree)].max())
    def xpos(node):                                              # horizontal position from the L/R path
        p = tree["path"][node] if node else ""
        return (int(p.replace("L", "0").replace("R", "1"), 2) + 0.5) / 2**len(p) if p else 0.5

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    stack = [0]
    while stack:
        node = stack.pop()
        depth = tree["depth"][node]
        if is_leaf(tree, node):
            label, colour = tree["path"][node], "white"
        else:
            for child in (tree["left"][node], tree["right"][node]):
                ax.plot([xpos(node), xpos(child)], [-depth, -depth - 1], color="gray", lw=0.8, zorder=1)
                stack.append(child)
            label = f"{tree['path'][node]}\\nx{tree['var'][node]+1} ≤ {tree['tau'][node]:.3f}"
            colour = AXIS_COLOUR[tree["var"][node]]
        ax.text(xpos(node), -depth, label, ha="center", va="center", fontsize=7.5, zorder=3,
                bbox=dict(boxstyle="round", fc=colour, ec="gray"))
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-D - 0.4, 0.4); ax.axis("off")
    ax.set_title(f"Fitted tree at depth {D}: left branch is x ≤ threshold, right branch is x > threshold\\nblue = splits x1, orange = splits x2, white = leaf")

    for leaf in leaves(tree):
        width = tree["hi"][leaf] - tree["lo"][leaf]
        bx.add_patch(Rectangle(tree["lo"][leaf], width[0], width[1], fc="#f2f2f2", ec="black", lw=0.8))
        bx.text(*(tree["lo"][leaf] + width / 2), f"{tree['path'][leaf]}\\n{tree['n'][leaf]:,}", ha="center", va="center", fontsize=7)
    bx.set_xlim(0, 1); bx.set_ylim(0, 1); bx.set_aspect("equal"); bx.set_xlabel("x1"); bx.set_ylabel("x2")
    bx.set_title("The leaf bins: name and number of points")
    plt.tight_layout(); plt.show()

def print_internal_nodes(tree):
    print("node A   split axis s_A   threshold t_A   bounds along x1 [l, u]   bounds along x2 [l, u]   left child mean   right child mean")
    for A in internal_nodes(tree):
        l, u = tree["lo"][A], tree["hi"][A]
        mu_L, mu_R = tree["ybar"][tree["left"][A]], tree["ybar"][tree["right"][A]]
        print(f"{tree['path'][A]:>6s}   x{tree['var'][A]+1:<14d} {tree['tau'][A]:13.4f}   [{l[0]:.4f}, {u[0]:.4f}]         [{l[1]:.4f}, {u[1]:.4f}]       {mu_L:13.4f}   {mu_R:16.4f}")

draw_tree_and_bins(cut(deep_tree, 4))
print_internal_nodes(cut(deep_tree, 4))'''))

# ------------------------------------------------------------------ 3 time / memory / node means picture
cells.append(M(r"""## 3. Time and memory of the fit, and the node means

### Why the time and memory are what they are

**Time.** To choose a split, scikit-learn sorts the points of the node along each variable and scans every possible threshold. Every level of the tree holds all $n$ points once (spread over its nodes), so one level costs about $n \log n$ operations per variable, and $D$ levels cost about $D$ times that. Time therefore grows a little faster than in proportion to $n$, and in proportion to $D$. Algorithm 1 afterwards never touches the data again, only the nodes. Its cost is the number of pairs: with $n_s$ nodes splitting axis $s$ there are $n_s(n_s-1)/2$ pairs, each a row of $V_s$ (16 bytes) and a value of $y_s$ (8 bytes). Section 5 prints the pair counts and the time.

**Memory.** It grows in proportion to $n$ and hardly at all with $D$:

| What is held | Bytes per point |
|---|---|
| inputs $x_i$ (2 numbers, 8 bytes each) | 16 |
| output $y_i$ | 8 |
| scikit-learn's working copy of the inputs (4-byte numbers) | 8 |
| scikit-learn's working arrays (order of the points, values being sorted) | about 12 to 20 |

The fitted tree itself is tiny: a few numbers per node.

The table measures both. "Extra memory during fit" is the peak memory of the process during the fit minus the memory just before it. Each row is run in a fresh Python process, so memory left over from earlier cells is not counted."""))
cells.append(C('''import sys, subprocess

FIT_ONCE = """
import sys, time, threading, psutil, numpy as np
from sklearn.tree import DecisionTreeRegressor
n, D = int(sys.argv[1]), int(sys.argv[2])
Q = np.array([[4.0, 1.5], [1.5, 3.0]]); b = np.array([-1.0, 2.0]); c = 0.7
rng = np.random.default_rng(1)
X = rng.uniform(size=(n, 2))
y = c + X @ b + 0.5 * np.einsum("ni,ij,nj->n", X, Q, X) + 0.01 * rng.normal(size=n)
process = psutil.Process(); before = process.memory_info().rss
peak, running = [before], [True]
def watch():
    while running[0]:
        peak[0] = max(peak[0], process.memory_info().rss); time.sleep(0.005)
watcher = threading.Thread(target=watch); watcher.start()
t0 = time.perf_counter()
model = DecisionTreeRegressor(max_depth=D, random_state=0).fit(X, y)
seconds = time.perf_counter() - t0
running[0] = False; watcher.join()
print(seconds, (X.nbytes + y.nbytes) / 1e6, (peak[0] - before) / 1e6, model.tree_.node_count)
"""

def measure_fit(n_points, D):
    out = subprocess.run([sys.executable, "-c", FIT_ONCE, str(n_points), str(D)], capture_output=True, text=True).stdout.split()
    seconds, data_mb, extra_mb, nodes = map(float, out)
    return seconds, data_mb, extra_mb, int(nodes)

print("        n   depth D   fit seconds   data (MB)   extra memory during fit (MB)   extra bytes per point   nodes in the tree")
for n_points, D in ((2_000_000, 4), (2_000_000, 8), (2_000_000, 12), (500_000, 12), (8_000_000, 12)):
    seconds, data_mb, extra_mb, nodes = measure_fit(n_points, D)
    print(f"{n_points:9,d} {D:9d} {seconds:13.1f} {data_mb:11.0f} {extra_mb:30.0f} {extra_mb * 1e6 / n_points:23.0f} {nodes:19,d}")'''))
cells.append(M("### Picture: the node means of the fitted tree\nTop row: each leaf bin filled with the colour of its node mean $\\bar y_\\ell$ (scale on the right), at depths 4, 8 and 12 of the same fitted tree. Bottom row: how many points landed in each bin, on a logarithmic colour scale (a few bins are much larger than the rest)."))
cells.append(C('''from matplotlib.colors import LogNorm

fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
for col, D in enumerate((4, 8, 12)):
    tree = cut(deep_tree, D)
    leaf = leaves(tree)
    for row, (values, cmap, label) in enumerate(((tree["ybar"], plt.cm.viridis, "node mean of y"), (tree["n"], plt.cm.YlGnBu, "points in the bin"))):
        ax = axes[row, col]
        vmin, vmax = (y.min(), y.max()) if row == 0 else (values[leaf].min(), values[leaf].max())
        scale = plt.Normalize(vmin, vmax) if row == 0 else LogNorm(vmin, vmax)      # counts: logarithmic colours
        for t in leaf:
            ax.add_patch(Rectangle(tree["lo"][t], *(tree["hi"][t] - tree["lo"][t]), fc=cmap(scale(values[t])),
                                   ec="white" if D < 12 else "none", lw=0.3))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xlabel("x1"); ax.set_ylabel("x2")
        ax.set_title(f"D = {D}: {len(leaf):,} bins" + (f", {n // len(leaf):,} points each on average" if row else ""))
        fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=cmap), ax=ax, label=label, fraction=0.046)
plt.tight_layout(); plt.show()'''))

# ------------------------------------------------------------------ 4 estimates
cells.append(M("## 4. Algorithm 1: from node means to the Hessian\n\n" + ALG_HESS + r"""

> ### The effective location
> The slope $\gamma_A$ computed from the two child means of node $A$ is the derivative $\partial f/\partial x_{s_A}$ **at one specific point** $z^A$. That point has one coordinate per axis, and the coordinate depends on whether the axis is the one $A$ splits:
> $$z^A_k=\begin{cases}(\ell^A_k+t_A+u^A_k)/3, & k=s_A \quad\text{(the split axis: average of the two ends and the threshold)}\\[4pt] (\ell^A_k+u^A_k)/2, & k\ne s_A \quad\text{(every other axis: the box centre)}\end{cases}$$
> On the split axis it equals the box centre only when $t_A$ is the midpoint, which a fitted tree does not give.
> Section 6 repeats the estimate with $(\ell+2t_A+u)/4$ on the split axis instead (midway between the two child centres), which is what ignoring the correction term amounts to.

**What each function does.**
- `slope(tree, A)`: $\gamma_A$ from the two child means of $A$.
- `effective_location(tree, A)`: the vector $z^A$.
- `row_system(tree, s)`: collects the nodes that split axis $s$, and builds $V_s$ and $y_s$ from every pair.
- `estimate_hessian(tree)`: for each axis, checks the rank of $V_s$ and solves for row $s$; then symmetrizes if every row was identified."""))
cells.append(C(FN["slope"] + "\n\n\n" + FN["effective_location"] + "\n\n\n" + FN["row_system"] + "\n\n\n" + FN["estimate_hessian"]))
cells.append(M("### One pair, step by step (depth 4)\nThe pair $A=$ `RL`, $B=$ `RR` of the depth-4 tree in Section 2. Both split $x_2$, so the pair gives one row of $V_2$ and one value of $y_2$. The last lines compare $\\Delta\\gamma$ with $v^\\top q_2$ for the true row $q_2=(Q_{21},Q_{22})$."))
cells.append(C('''tree = cut(deep_tree, 4)
A = tree["path"].index("RL")
B = tree["path"].index("RR")
s = tree["var"][A]                                               # 0 means x1, 1 means x2
assert tree["var"][B] == s

step = {}
for name, node in (("A", A), ("B", B)):
    l, u, t = tree["lo"][node], tree["hi"][node], tree["tau"][node]
    mu_L = tree["ybar"][tree["left"][node]]
    mu_R = tree["ybar"][tree["right"][node]]
    gamma = (mu_R - mu_L) / ((u[s] - l[s]) / 2)
    z = (l + u) / 2                                              # box centre on every axis ...
    z[s] = (l[s] + t + u[s]) / 3                                 # ... replaced on the split axis
    step[name] = (gamma, z)
    other = 1 - s
    print(f"{name} = {tree['path'][node]}:  splits x{s+1} at t = {t:.6f}")
    print(f"    bounds   x1: [{l[0]:.6f}, {u[0]:.6f}]    x2: [{l[1]:.6f}, {u[1]:.6f}]")
    print(f"    child means   mu_L = {mu_L:.6f}   mu_R = {mu_R:.6f}")
    print(f"    gamma_{name} = ({mu_R:.6f} - {mu_L:.6f}) / (({u[s]:.6f} - {l[s]:.6f}) / 2) = {gamma:.6f}")
    print(f"    EFFECTIVE LOCATION z^{name}")
    print(f"        on x{s+1} (split axis):  ({l[s]:.6f} + {t:.6f} + {u[s]:.6f}) / 3 = {z[s]:.6f}     (box centre would be {(l[s] + u[s]) / 2:.6f})")
    print(f"        on x{other+1} (other axis):  ({l[other]:.6f} + {u[other]:.6f}) / 2 = {z[other]:.6f}")
    print()

gamma_A, z_A = step["A"]
gamma_B, z_B = step["B"]
v = z_B - z_A
d_gamma = gamma_B - gamma_A
print(f"row appended to V_{s+1}:    v = z^B - z^A = [{v[0]:.6f}, {v[1]:.6f}]")
print(f"value appended to y_{s+1}:  gamma_B - gamma_A = {d_gamma:.6f}")
print()
print(f"true row q_{s+1} = [{Q[s, 0]}, {Q[s, 1]}]:   v . q_{s+1} = {v @ Q[s]:.6f}")

exact_means = f((tree["lo"] + tree["hi"]) / 2) + ((tree["hi"] - tree["lo"])**2 @ np.diag(Q)) / 24
d_gamma_exact = slope(tree, B, exact_means) - slope(tree, A, exact_means)
print(f"with exact box means instead of the tree's node means:  gamma_B - gamma_A = {d_gamma_exact:.6f}")'''))
cells.append(C('''fig, ax = plt.subplots(figsize=(10, 6.5))
for name, node, shade in (("A", A, ("#fde0c5", "#f4a582")), ("B", B, ("#c6dbef", "#6baed6"))):
    gamma, z = step[name]
    for child, colour, side in ((tree["left"][node], shade[0], "left"), (tree["right"][node], shade[1], "right")):
        l, u = tree["lo"][child], tree["hi"][child]
        ax.add_patch(Rectangle(l, *(u - l), fc=colour, ec="black"))
        ax.text(*((l + u) / 2 + np.array([0.0, 0.035 if side == "right" else -0.07])), f"{side} child of {name}\\nmean {tree['ybar'][child]:.4f}", ha="center", va="center", fontsize=9)
    l, u = tree["lo"][node], tree["hi"][node]
    ax.add_patch(Rectangle(l, *(u - l), fill=False, ec="black", lw=3))
    centre = (l + u) / 2
    ax.plot(*centre, "x", color="black", ms=10, zorder=5)
    ax.plot(*z, "o", color="red", ms=12, mec="black", zorder=6)
    ax.text(z[0], z[1] - 0.05, f"z^{name} = ({z[0]:.3f}, {z[1]:.3f})\\ngamma_{name} = {gamma:.3f}", ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round", fc="white", ec="gray"))
ax.annotate("", xy=z_B, xytext=z_A, arrowprops=dict(arrowstyle="->", lw=2.5, color="red"), zorder=7)
lo_all = np.minimum(tree["lo"][A], tree["lo"][B]); hi_all = np.maximum(tree["hi"][A], tree["hi"][B])
ax.set_xlim(lo_all[0] - 0.02, hi_all[0] + 0.02); ax.set_ylim(lo_all[1] - 0.02, hi_all[1] + 0.02)
ax.set_xlabel("x1"); ax.set_ylabel("x2")
ax.set_title(f"A = {tree['path'][A]} and B = {tree['path'][B]} both split x{s+1}\\n"
             f"red dot = effective location z, × = box centre, red arrow = v = z^B − z^A = ({v[0]:.3f}, {v[1]:.3f})\\n"
             f"gamma_B − gamma_A = {d_gamma:.3f}", fontsize=11)
plt.tight_layout(); plt.show()'''))
cells.append(M("### The whole row system for one axis (depth 4)\nAll internal nodes of the depth-4 tree that split $x_2$, the system $V_2\\,q_2 = y_2$ built from every pair of them, its rank, and its least-squares solution."))
cells.append(C('''V, y_s, nodes = row_system(tree, s)
print(f"nodes that split x{s+1}: {[tree['path'][node] for node in nodes]}")
print(f"{len(nodes)} nodes give {len(V)} pairs")
print()
print(f"first 8 rows of V_{s+1}                 first 8 values of y_{s+1}     pair")
first, second = np.triu_indices(len(nodes), k=1)
for row in range(8):
    print(f"   [{V[row, 0]:9.5f}, {V[row, 1]:9.5f}]            {y_s[row]:9.5f}              ({tree['path'][nodes[first[row]]]}, {tree['path'][nodes[second[row]]]})")
print()
print(f"rank of V_{s+1} = {np.linalg.matrix_rank(V)}   (needs to be 2)")
q = np.linalg.lstsq(V, y_s, rcond=None)[0]
print(f"least-squares solution q_{s+1} = [{q[0]:.4f}, {q[1]:.4f}]        true row = [{Q[s, 0]}, {Q[s, 1]}]")'''))

cells.append(M(r"""### The 2D steps of Appendix B, inside Algorithm 1

The earlier 2D pseudocode (Appendix B) gets each second derivative from **one chosen pair** of nodes:

| Entry | Pair of nodes | Formula |
|---|---|---|
| $H_{ss}$ (diagonal) | a node $A$ that splits $x_s$ and its child $A'$ that also splits $x_s$ | $\dfrac{\gamma_{A'}-\gamma_A}{z^{A'}_s-z^A_s}$ |
| $H_{12}$ (mixed) | the two children $B, T$ of a node that splits $x_2$, both splitting $x_1$ | $\dfrac{\gamma_T-\gamma_B-v_1 H_{11}}{v_2},\quad v=z^T-z^B$ |

Each of these pairs is one row of $V_s$ in Algorithm 1. The diagonal pair has $v$ pointing only along $x_s$, so its row reads $v_s\,H_{ss}=\Delta\gamma$. The mixed pair's row reads $v_1 H_{11}+v_2 H_{12}=\Delta\gamma$. Algorithm 1 uses these rows together with every other same-axis pair and solves them all at once.

The cell below finds such pairs in the depth-6 tree and applies the three Appendix B formulas, once with exact box means and once with the tree's node means."""))
cells.append(C('''def child_on_same_axis(tree, s):
    """First node A that splits x_s and has a child A' that also splits x_s."""
    for A in internal_nodes(tree):
        if tree["var"][A] != s:
            continue
        for child in (tree["left"][A], tree["right"][A]):
            if not is_leaf(tree, child) and tree["var"][child] == s:
                return A, child

def children_split_x1_under_x2_split(tree):
    """Last node that splits x2 and whose two children B, T both split x1."""
    found = None
    for G in internal_nodes(tree):
        B, T = tree["left"][G], tree["right"][G]
        if tree["var"][G] == 1 and not is_leaf(tree, B) and not is_leaf(tree, T) and tree["var"][B] == 0 and tree["var"][T] == 0:
            found = (B, T)
    return found

tree = cut(deep_tree, 6)
path = tree["path"]
exact_means = f((tree["lo"] + tree["hi"]) / 2) + ((tree["hi"] - tree["lo"])**2 @ np.diag(Q)) / 24

for label, means in (("exact box means", exact_means), ("node means from the tree", tree["ybar"])):
    H = np.full((2, 2), np.nan)
    print(label)

    for s in (0, 1):                                             # diagonal entries
        A, A_child = child_on_same_axis(tree, s)
        d_gamma = slope(tree, A_child, means) - slope(tree, A, means)
        v = effective_location(tree, A_child) - effective_location(tree, A)
        H[s, s] = d_gamma / v[s]
        print(f"   H{s+1}{s+1}: A = {path[A]}, A' = {path[A_child]}   v = [{v[0]:.4f}, {v[1]:.4f}]   H{s+1}{s+1} = {d_gamma:.4f} / {v[s]:.4f} = {H[s, s]:.4f}     true {Q[s, s]}")

    B, T = children_split_x1_under_x2_split(tree)                # mixed entry
    d_gamma = slope(tree, T, means) - slope(tree, B, means)
    v = effective_location(tree, T) - effective_location(tree, B)
    H[0, 1] = (d_gamma - v[0] * H[0, 0]) / v[1]
    H[1, 0] = H[0, 1]
    print(f"   H12: B = {path[B]}, T = {path[T]}   v = [{v[0]:.4f}, {v[1]:.4f}]   H12 = ({d_gamma:.4f} - {v[0]:.4f} * {H[0, 0]:.4f}) / {v[1]:.4f} = {H[0, 1]:.4f}     true {Q[0, 1]}")
    print()'''))

# ------------------------------------------------------------------ 5 vs truth
cells.append(M("## 5. The estimated Hessian against the true Hessian\n$n = 2{,}000{,}000$, one fitted tree, at each depth. For each axis: how many nodes split it, how many pairs they give, the rank of $V_s$, and the estimated row $\\widetilde q_s$. Then $\\widehat Q$ next to the true Hessian. The last number is the time Algorithm 1 took on the already fitted tree."))
cells.append(C('''def show_estimate(D, Q_hat, Q_rows, info, seconds):
    print(f"depth D = {D}        (Algorithm 1 took {seconds:.2f} seconds)")
    print("   axis   nodes       pairs   rank    estimated row of Q          true row")
    for s in range(2):
        nodes, pairs, rank = info[s]
        print(f"   x{s+1} {nodes:8,d} {pairs:11,d} {rank:6d}    [{Q_rows[s, 0]:8.4f} {Q_rows[s, 1]:8.4f}]         [{Q[s, 0]:5.2f} {Q[s, 1]:5.2f}]")
    if Q_hat is None:
        print("   Q_hat: not reported, a row is unidentified")
    else:
        print(f"   Q_hat (symmetrized) = [{Q_hat[0, 0]:8.4f} {Q_hat[0, 1]:8.4f}; {Q_hat[1, 0]:8.4f} {Q_hat[1, 1]:8.4f}]      largest |Q_hat - Q| = {np.abs(Q_hat - Q).max():.4f}")
    print()

for D in (2, 4, 6, 8, 10, 12):
    tree = cut(deep_tree, D)
    t0 = time.perf_counter()
    Q_hat, Q_rows, info = estimate_hessian(tree)
    show_estimate(D, Q_hat, Q_rows, info, time.perf_counter() - t0)'''))
cells.append(M("### Picture: the effective locations and their slopes\nOne dot per internal node, placed at its effective location $z^A$ and coloured by its slope $\\gamma_A$. Top row: nodes that split $x_1$ (their slopes are $\\partial f/\\partial x_1$). Bottom row: nodes that split $x_2$. Row $s$ of the Hessian is how $\\gamma$ changes across the panel: along $x_1$ for $Q_{s1}$, along $x_2$ for $Q_{s2}$."))
cells.append(C('''fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
for col, D in enumerate((4, 8, 12)):
    tree = cut(deep_tree, D)
    for s in range(2):
        ax = axes[s, col]
        nodes = [node for node in internal_nodes(tree) if tree["var"][node] == s]
        Z = np.array([effective_location(tree, node) for node in nodes])
        gamma = np.array([slope(tree, node) for node in nodes])
        low, high = np.percentile(gamma, [2, 98])
        dots = ax.scatter(Z[:, 0], Z[:, 1], c=gamma, cmap="viridis", vmin=low, vmax=high, s=60 if D == 4 else 14 if D == 8 else 4)
        fig.colorbar(dots, ax=ax, label=f"slope gamma_A along x{s+1}", fraction=0.046)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xlabel("x1"); ax.set_ylabel("x2")
        ax.set_title(f"D = {D}: {len(nodes):,} nodes split x{s+1}")
plt.tight_layout(); plt.show()'''))

# ------------------------------------------------------------------ grid + 6 H1
cells.append(M(r"""## 6. H1: the correction term as the tree gets deeper

**The runs used in Sections 6 to 8.** For each sample size $n$, 5 independent data sets are drawn, a tree is fitted to depth 12 on each, and Algorithm 1 is run on that tree at depths 6, 8, 10 and 12."""))
cells.append(C('''sizes = (125_000, 500_000, 2_000_000, 8_000_000)
depths = (6, 8, 10, 12)
REPS = 5
runs = {}                    # (n, D) -> list over data sets of (Q_hat or None, Q_rows, info)
trees_2m = []                # the depth-12 trees fitted at n = 2,000,000
t0 = time.perf_counter()
for n_points in sizes:
    for rep in range(REPS):
        Xr, yr = make_data(n_points, seed=100 + rep)
        deep = fit_tree(Xr, yr, D_MAX)
        if n_points == 2_000_000:
            trees_2m.append(deep)
        for D in depths:
            runs.setdefault((n_points, D), []).append(estimate_hessian(cut(deep, D)))
    print(f"n = {n_points:9,d} done after {time.perf_counter() - t0:5.0f} seconds")'''))
cells.append(M(r"""**A controlled experiment with hand-made node means.** Algorithm 1 itself never adds or subtracts a correction term: it only reads node means, and in a fitted tree the correction is already inside them. To see the effect of the correction alone, this one table does **not** use the fitted tree's node means. It keeps only the boxes of the trees fitted at $n=2{,}000{,}000$ and replaces every node mean by the exact box mean, $f$ at the centre plus the correction term of Section 1. That is the node mean a tree would have with unlimited data, so there is no sampling noise. Algorithm 1 is then run twice on those means, differing only in where each slope is placed on its split axis:

- **(a)** the average size of the correction term in a leaf;
- **(b)** the estimate $\widetilde Q$ when the correction is **ignored**: the slope is placed at $(\ell+2t+u)/4$, midway between the two child centres, as if a node mean were $f$ at the box centre;
- **(c)** the estimate $\widetilde Q$ when the correction is **used**: the slope is placed at the effective location $(\ell+t+u)/3$, which is Algorithm 1 as written.

"Largest error" is the largest $|\widetilde Q_{sk}-Q_{sk}|$ over the four entries, averaged over the 5 trees."""))
cells.append(C('''print("No sampling noise. Boxes from the 5 trees fitted at n = 2,000,000.   True Q = [4.0 1.5; 1.5 3.0]")
print()
print("           (a)                    (b) slope midway (correction ignored)                 (c) slope at effective location")
print("depth D    mean correction term   largest error   mean estimate [Q11 Q12 Q21 Q22]         largest error")
h1_table = {}                # D -> (largest error with correction ignored, with correction used)
for D in (4, 6, 8, 10, 12):
    corr_size, err_ignored, err_used, rows_ignored = [], [], [], []
    for deep in trees_2m:
        tree = cut(deep, D)
        correction_term = ((tree["hi"] - tree["lo"])**2 @ np.diag(Q)) / 24
        exact_means = f((tree["lo"] + tree["hi"]) / 2) + correction_term
        corr_size.append(correction_term[leaves(tree)].mean())
        ignored = estimate_hessian(tree, ybar=exact_means, use_correction=False)[1]
        used = estimate_hessian(tree, ybar=exact_means, use_correction=True)[1]
        err_ignored.append(np.abs(ignored - Q).max())
        err_used.append(np.abs(used - Q).max())
        rows_ignored.append(ignored.ravel())
    avg = np.mean(rows_ignored, axis=0)
    h1_table[D] = (np.mean(err_ignored), np.mean(err_used))
    print(f"{D:7d}    {np.mean(corr_size):20.2e}   {np.mean(err_ignored):13.4f}   [{avg[0]:7.4f} {avg[1]:7.4f} {avg[2]:7.4f} {avg[3]:7.4f}]   {np.mean(err_used):20.1e}")'''))
cells.append(M("**(d) With data.** The signed error ($\\widetilde Q_{sk}$ − true value) of each entry at $n=2{,}000{,}000$, averaged over the 5 data sets, with the standard error of that average. A correction effect that builds up with depth would show as a signed error that moves away from zero as $D$ grows."))
cells.append(C('''print("n = 2,000,000: mean of (estimated entry - true) +/- standard error over 5 data sets")
print()
print("depth D          Q11                   Q12                   Q21                   Q22")
h1_signed = {}               # D -> (mean, standard error) for Q11, Q12, Q21, Q22
for D in depths:
    h1_signed[D] = []
    line = f"{D:7d}  "
    for s in range(2):
        for k in range(2):
            values = np.array([run[1][s, k] - Q[s, k] for run in runs[(2_000_000, D)]])
            mean, se = values.mean(), values.std(ddof=1) / np.sqrt(len(values))
            h1_signed[D].append((mean, se))
            line += f"  {mean:+8.4f} +/- {se:6.4f}"
    print(line)'''))
cells.append(M("**(e) The same comparison on the fitted trees' own node means.** Nothing is built by hand here: Algorithm 1 reads the real node means of the 5 trees fitted at $n=2{,}000{,}000$, once with each slope at its effective location and once with each slope midway between the child centres. Each cell is the mean of (estimated entry − true value) over the 5 data sets, plus or minus its standard error."))
cells.append(C('''print("Real node means, n = 2,000,000, 5 data sets: mean of (estimated entry - true) +/- standard error")
for use_correction, title in ((True, "slope at the effective location (l + t + u) / 3"), (False, "slope midway between the child centres (l + 2t + u) / 4")):
    print()
    print(title)
    print("depth D          Q11                   Q12                   Q21                   Q22")
    for D in (4, 6, 8, 10, 12):
        errors = np.array([estimate_hessian(cut(deep, D), use_correction=use_correction)[1] - Q for deep in trees_2m])
        mean = errors.mean(axis=0)
        se = errors.std(axis=0, ddof=1) / np.sqrt(len(errors))
        line = f"{D:7d}  "
        for s in range(2):
            for k in range(2):
                line += f"  {mean[s, k]:+8.4f} +/- {se[s, k]:6.4f}"
        print(line)'''))
cells.append(M("### Picture for H1\nLeft: the no-noise error of the table above against depth, with the correction ignored and with it used (logarithmic axis). Right: the signed error with data, one panel per entry; the dot is the mean over the 5 data sets, the bar is plus and minus two standard errors, the dashed line is zero error."))
cells.append(C('''ENTRY = [(0, 0), (0, 1), (1, 0), (1, 1)]                       # (row s, column k) of Q
ENTRY_NAME = ["Q11", "Q12", "Q21", "Q22"]

fig = plt.figure(figsize=(16, 4.8))
grid = fig.add_gridspec(1, 5, width_ratios=[1.5, 1, 1, 1, 1])
ax = fig.add_subplot(grid[0])
h1_depths = sorted(h1_table)
ax.plot(h1_depths, [h1_table[D][0] for D in h1_depths], "o-", color="tab:red", lw=2, label="correction ignored")
ax.plot(h1_depths, [h1_table[D][1] for D in h1_depths], "s-", color="tab:blue", lw=2, label="correction used (effective location)")
ax.set_yscale("log"); ax.set_xticks(h1_depths); ax.set_xlabel("depth D"); ax.set_ylabel("largest |estimated entry − true|")
ax.set_title("No sampling noise"); ax.legend(loc="center right"); ax.grid(alpha=0.3)

limit = 1.3 * max(abs(m) + 2 * se for D in depths for (m, se) in h1_signed[D])
for i in range(4):
    bx = fig.add_subplot(grid[i + 1])
    means = [h1_signed[D][i][0] for D in depths]
    bars = [2 * h1_signed[D][i][1] for D in depths]
    bx.errorbar(depths, means, yerr=bars, fmt="o-", color="tab:blue", capsize=4, lw=1.5)
    bx.axhline(0, color="black", ls="--")
    bx.set_ylim(-limit, limit); bx.set_xticks(depths); bx.set_xlabel("depth D"); bx.grid(alpha=0.3)
    bx.set_title(f"{ENTRY_NAME[i]}: with data, n = 2,000,000")
    if i == 0:
        bx.set_ylabel("estimated − true")
    else:
        bx.set_yticklabels([])
plt.tight_layout(); plt.show()'''))

# ------------------------------------------------------------------ 7/8 H2 H3
cells.append(M(r"""## 7. H2: more points

Same runs. For each data set the error is the largest $|\widehat Q_{sk}-Q_{sk}|$ over the entries. The table gives the median and the largest of that error over the 5 data sets, and in how many of the 5 data sets every row passed the rank check of Algorithm 1 (so a full $\widehat Q$ exists)."""))
cells.append(C('''results = {}
print("        n   depth D   points/leaf   data sets, every row full rank   median error of Q_hat   largest error of Q_hat")
for n_points in sizes:
    for D in depths:
        errors = [np.abs(run[0] - Q).max() for run in runs[(n_points, D)] if run[0] is not None]
        results[(n_points, D)] = np.median(errors) if errors else np.nan
        print(f"{n_points:9,d} {D:9d} {n_points // 2**D:13,d} {len(errors):29d} {results[(n_points, D)]:23.4f} {max(errors) if errors else np.nan:24.4f}")
    print()'''))
cells.append(M("### Pictures for H2\nFirst picture: every estimate against the true value. One panel per entry of the Hessian; each dot is one data set (5 per sample size and depth), the dashed line is the true value, colours are depths. Second picture, left: the error of $\\widehat Q$ against $n$ on logarithmic axes, with the grey line showing the slope of $1/\\sqrt n$ for reference. Right: the same errors as a coloured table."))
cells.append(C('''def estimates_against(x_values, x_label, groups, group_label, pick_runs):
    """One panel per entry of Q: the estimate from every data set, against the true value."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    spread = np.max(np.abs([run[1] - Q for key in runs for run in runs[key]]))
    for i, (s, k) in enumerate(ENTRY):
        ax = axes[i]
        for g, group in enumerate(groups):
            shift = (g - (len(groups) - 1) / 2) * 0.13
            for x_index, x in enumerate(x_values):
                values = [run[1][s, k] for run in pick_runs(x, group)]
                ax.plot([x_index + shift] * len(values), values, "o", color=f"C{g}", ms=5, alpha=0.75,
                        label=f"{group_label} = {group:,}" if x_index == 0 else None)
        ax.axhline(Q[s, k], color="black", ls="--")
        ax.set_ylim(Q[s, k] - 1.1 * spread, Q[s, k] + 1.1 * spread)
        ax.set_xticks(range(len(x_values))); ax.set_xticklabels([f"{x:,}" for x in x_values]); ax.set_xlabel(x_label)
        ax.set_title(f"{ENTRY_NAME[i]}   (true value {Q[s, k]})"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("estimated entry of Q"); axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.show()

estimates_against(sizes, "sample size n", depths, "D", lambda n_points, D: runs[(n_points, D)])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 4.8))
for D in depths:
    ax.plot(sizes, [results[(n_points, D)] for n_points in sizes], "o-", lw=2, label=f"D = {D}")
reference = results[(sizes[0], depths[0])] * np.sqrt(sizes[0] / np.array(sizes))
ax.plot(sizes, reference, color="gray", ls=":", lw=2, label="slope of 1/√n")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(sizes); ax.set_xticklabels([f"{v:,}" for v in sizes]); ax.minorticks_off(); ax.set_yscale("log")
ax.set_xlabel("sample size n"); ax.set_ylabel("median over data sets of largest |Q_hat − Q|"); ax.set_title("Error of Q_hat against n"); ax.legend(); ax.grid(alpha=0.3)

table = np.array([[results[(n_points, D)] for D in depths] for n_points in sizes])
image = bx.imshow(np.log10(table), cmap="YlOrRd", aspect="auto")
for r in range(len(sizes)):
    for col in range(len(depths)):
        bx.text(col, r, f"{table[r, col]:.4f}", ha="center", va="center", fontsize=12)
bx.set_xticks(range(len(depths))); bx.set_xticklabels([f"D = {D}" for D in depths])
bx.set_yticks(range(len(sizes))); bx.set_yticklabels([f"n = {v:,}" for v in sizes])
bx.set_title("Same errors as a table (darker = larger error)")
plt.tight_layout(); plt.show()'''))
cells.append(M(r"""## 8. H3: deeper tree, narrower boxes

The same results as Section 7, now read along the depth $D$ at fixed $n$. The table adds, for the tree fitted in Section 2, the leaf widths and the number of nodes and pairs Algorithm 1 uses."""))
cells.append(C('''h3_table = {}                # D -> (median leaf width, points per leaf, pairs)
print("depth D   median leaf width   points/leaf at n = 2,000,000   nodes split x1 / x2   pairs for x1 / x2")
for D in depths:
    tree = cut(deep_tree, D)
    widths = (tree["hi"] - tree["lo"])[leaves(tree)]
    info = estimate_hessian(tree)[2]
    print(f"{D:7d} {np.median(widths):19.4f} {n // 2**D:30,d}   {info[0][0]:8,d} / {info[1][0]:<8,d}   {info[0][1]:9,d} / {info[1][1]:<9,d}")
    h3_table[D] = (np.median(widths), n / 2**D, info[0][1] + info[1][1])'''))
cells.append(M("### Pictures for H3\nFirst picture: every estimate against the true value, now along depth; colours are sample sizes. Second picture, left: the error of $\\widehat Q$ against depth. Right: what changes with depth at $n=2{,}000{,}000$: the median leaf width, the points per leaf and the number of pairs, each divided by its value at $D=6$."))
cells.append(C('''estimates_against(depths, "depth D", sizes, "n", lambda D, n_points: runs[(n_points, D)])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 4.8))
for n_points in sizes:
    ax.plot(depths, [results[(n_points, D)] for D in depths], "o-", lw=2, label=f"n = {n_points:,}")
ax.set_yscale("log"); ax.set_xticks(depths); ax.set_xlabel("depth D"); ax.set_ylabel("median over data sets of largest |Q_hat − Q|")
ax.set_title("Error of Q_hat against depth"); ax.legend(); ax.grid(alpha=0.3)

for name, column in (("median leaf width", 0), ("points per leaf", 1), ("pairs (both axes)", 2)):
    values = np.array([h3_table[D][column] for D in depths], dtype=float)
    bx.plot(depths, values / values[0], "o-", lw=2, label=name)
bx.set_yscale("log"); bx.set_xticks(depths); bx.set_xlabel("depth D"); bx.set_ylabel("value divided by its value at D = 6")
bx.set_title("What changes with depth, n = 2,000,000"); bx.legend(); bx.grid(alpha=0.3)
plt.tight_layout(); plt.show()'''))

# ------------------------------------------------------------------ 9 conclusions + appendix
cells.append(M(r"""## 9. Conclusions (Tony)

**H1. The correction term compounds as the tree gets deeper.** A node mean is the expected value of $f$ over the box, not $f$ at the expected point. For a uniform distribution on the box the difference is the correction term. The controlled experiment, which uses the tree's boxes with exact box means, confirms that it matters: ignoring it gives errors of 0.25 at depth 4, while the effective location recovers the Hessian exactly (Section 6, table (a)–(c)). The fitted tree's own node means show the same bias when it is ignored (Section 6, table (e)). However, the effect does not compound with depth as I predicted. It shrinks, from 0.25 at depth 4 to 0.016 at depth 12.

**H2. More points, better estimate.** Supported. The error decreases as the sample size increases at every depth, at close to the $1/\sqrt n$ rate, because every node mean is an average over more points (Section 7).

**H3. The error grows with depth because the widths shrink.** Not supported for Algorithm 1. I expected the error to grow as the widths shrink, but it shows no trend with depth (Section 8). A possible reason, to be investigated: the noise of a slope depends on the number of points in the node and not on its width, so each level of the tree carries about the same information.

---
## Appendix A. The full algorithm

""" + ALG_TREE + "\n\n" + ALG_HESS + """

## Appendix B. The earlier 2D pseudocode (`hessian_2d.tex`)
```
""" + OLD + "\n```"))

nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "deep_tree_hessian.ipynb")
