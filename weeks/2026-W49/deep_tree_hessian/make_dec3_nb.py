"""Builds dec3_nonquadratic_hessian.ipynb (a skeleton: text and algorithm boxes, empty code cells).
Run from the deep_tree_hessian folder: python make_dec3_nb.py
Then: jupyter nbconvert --to html dec3_nonquadratic_hessian.ipynb; python inline_mathjax.py tex-svg.js dec3_nonquadratic_hessian.html"""
import nbformat as nbf

# Appendix A and B, copied verbatim from the last cell of the Nov 25 notebook
last = nbf.read("deep_tree_hessian.ipynb", as_version=4).cells[-1].source
APPENDIX = last[last.index("---\n## Appendix A"):]
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []


def todo(text):
    """An empty code cell for Tony, with one comment line saying what it should produce."""
    cells.append(C("# Tony: " + text + "\n"))


# --------------------------------------------------------------------------- title
cells.append(M(r"""# Beyond quadratics: the average Hessian from a tree (Dec 3 to-dos)

This notebook is a skeleton. The text, the algorithm boxes and the cost estimates are filled in; every code cell and every conclusion is yours to write.

**The to-dos from the Dec 3 meeting with Nathan, in order**

| # | To-do | Section |
|---|---|---|
| 1 | Depth axis starts at 2 (or 3) instead of 4, so the error can be watched from the start | 3 |
| 2 | About 20 repetitions, each with a new random quadratic and new data; bars show the spread over repetitions | 3 |
| 3 | Plot the absolute error, not the signed error | 4 |
| 4 | Sample size as large as the machine allows (try 10 million) | 1, 4 |
| 5 | A non-quadratic, twice differentiable function (sigmoid blend of two quadratics); the target is the average Hessian, its reference value by Monte Carlo | 5, 6 |
| 6 | A tree of your own with midpoint splits: Algorithm 1 on a small subtree in each coarse cell, then the area-weighted average | 7, 8 |

Random splits and higher dimensions come after Section 8 works.

**Contents.** 0 Setup · 1 Time and space before running · Part I (quadratic): 2 a random quadratic, 3 repetitions over depth, 4 the plot · Part II (non-quadratic): 5 the sigmoid blend, 6 the reference value by Monte Carlo · Part III (your own tree): 7 the midpoint tree, 8 the average Hessian against the reference · 9 Conclusions · Appendix A and B (unchanged from the Nov 25 notebook)"""))

# --------------------------------------------------------------------------- 0 setup
cells.append(M(r"""## 0. Setup
**What this chunk does.** Imports (numpy, matplotlib, scikit-learn, time, psutil) and one random number generator with a fixed seed, so every run can be repeated. If you reuse functions from the Nov 25 notebook (`fit_tree`, `cut`, `slope`, `effective_location`, `row_system`, `estimate_hessian` in `deep_tree_hessian.py`), import them here."""))
todo("imports, seed, and (optionally) `from deep_tree_hessian import ...`")

# --------------------------------------------------------------------------- 1 cost
cells.append(M(r"""## 1. Time and space before running

The aim of this section is a check you can do yourself, with pencil and one short measurement, before starting a long run. It has four steps.

$$
\begin{array}{l}
\textbf{Checking a run before starting it}\\[4pt]
\textbf{1. Count.}\ \text{Write time and memory as a function of the sizes: } n \text{ (points)},\ D \text{ (depth)},\ R \text{ (repetitions)}.\\
\qquad \text{Only the shape matters here, e.g. time} \approx a\cdot n\log n \cdot D,\ \ \text{memory} \approx b\cdot n.\\[2pt]
\textbf{2. Calibrate.}\ \text{Run one small case and time it. That gives the constants } a, b \text{ for your machine.}\\[2pt]
\textbf{3. Check the shape.}\ \text{Run a second size (e.g. } 10\times \text{ larger). The ratio of the two times must match step 1.}\\
\qquad \text{If it does not, the count in step 1 is wrong, and the extrapolation in step 4 cannot be trusted.}\\[2pt]
\textbf{4. Multiply out.}\ \text{Add up every run of the planned grid. Compare the total time with what you can wait,}\\
\qquad \text{and the largest memory held at one time (not the sum) with the RAM of the machine.}
\end{array}
$$

### 1.1 Memory: count bytes

A float64 number takes 8 bytes. So one column of $n = 10^7$ numbers takes $8\times 10^7$ bytes $= 80$ MB. Everything else follows from counting columns.

| What is held during one sklearn fit, $d=2$ inputs | Bytes per point | At $n=10^7$ |
|---|---|---|
| inputs $x_i$ (2 float64) | 16 | 160 MB |
| output $y_i$ (1 float64) | 8 | 80 MB |
| scikit-learn's float32 copy of the inputs | 8 | 80 MB |
| scikit-learn's working arrays (order of the points, values being sorted) | about 12 | 120 MB |
| **total** | **about 44** | **about 0.44 GB** |

The fitted tree is tiny next to this: at depth 12 it has $2^{13}-1 = 8{,}191$ nodes, a few numbers each.

Two consequences for the plan:
- **Repetitions do not add memory** if each repetition draws its data, fits, keeps only the estimates (a few numbers), and lets the data go before the next repetition. Memory is set by the largest single run, not by $R$.
- **Making $y$ creates temporary arrays.** Each intermediate expression such as `X[:, 0] ** 2` is a new column of $n$ numbers (80 MB at $n=10^7$). The sigmoid blend of Section 5 has a handful of them, so add a few hundred MB at the moment $y$ is computed.

**Measured** (cloud machine, Linux, 4 cores, 15 GB RAM, Dec 6; same measurement as Section 3 of the Nov 25 notebook): at $n = 10^7$, depth 12, the data took 240 MB and the fit needed 201 MB on top, about 20 bytes per point, and the whole Python process peaked at 0.60 GB. The prediction above was 0.44 GB for data plus fit, the measurement 0.44 GB. A MacBook Pro has 16 GB or more, so memory is not the limit at $n=10^7$; it would become one somewhere near $n = 10^8$ to $10^9$.

### 1.2 Time of the sklearn fits: count, then calibrate

**Count.** To choose one split, scikit-learn sorts the points of the node along each input and scans every threshold: about $n_A \log n_A$ steps for a node with $n_A$ points. Every level of the tree holds all $n$ points once (spread over its nodes), so one level costs about $d\cdot n\log n$, and $D$ levels about $D$ times that:

$$\text{time of one fit} \;\approx\; a\cdot d\cdot n\log n\cdot D .$$

**Calibrate and check the shape.** Measured on the same cloud machine, Dec 6:

| $n$ | depth | fit seconds |
|---|---|---|
| 1,000,000 | 12 | 2.5 |
| 10,000,000 | 12 | 33.8 |
| 10,000,000 | 2 | 6.8 |

From $10^6$ to $10^7$ points the count predicts a ratio of $10\cdot \log(10^7)/\log(10^6) = 11.7$. The measured ratio is $33.8/2.5 = 13.5$. That is close enough to trust the shape (the extra 15% is the computer's memory cache, which works less well once the data stop fitting in it). The depth column is less clean: depth 2 costs 6.8 s, not $2/12$ of 33.8 s, because converting and sorting the data at the top of the tree costs a fixed amount. So for depth the model is "a fixed start-up cost, then about $(33.8-6.8)/10 = 2.7$ s per extra level" at $n=10^7$.

**Multiply out: the depth grid is where the plan matters.** Nathan's grid is depths 2 to 12 and about 20 repetitions.
- *Fit each depth separately:* $\sum_{D=2}^{12}\bigl(6.8 + 2.7\,(D-2)\bigr) \approx 75 + 149 = 224$ s per repetition at $n=10^7$, so about **75 minutes** for 20 repetitions.
- *Fit once at depth 12 and cut it* (the `cut` function of the Nov 25 notebook; CART grows from the top, so the cut tree equals a `max_depth` fit, which `test_and_run.py` checks): 34 s per repetition, about **11 minutes** for 20 repetitions.

With smaller sample sizes in the same grid (say $n = 1.25\times10^5,\ 5\times 10^5,\ 2\times 10^6,\ 10^7$) the largest one dominates: the smaller three add about 10 s per repetition. Your Mac will differ from the cloud machine by some factor (often faster on Apple silicon), which is why step 2 is done on your own machine below.

### 1.3 Time and memory of Algorithm 1 itself: watch the pairs

Algorithm 1 never touches the data, only the internal nodes. But it uses **every pair** of nodes that split the same axis. A tree of depth $D$ has $2^D - 1$ internal nodes, about half per axis in 2D, so axis $s$ has about $2^{D-1}$ nodes and

$$\text{pairs on axis } s \;\approx\; \tfrac12\bigl(2^{D-1}\bigr)^2 = 2^{2D-3},\qquad \text{each pair a row of } V_s \text{ (16 bytes) and a value of } y_s \text{ (8 bytes)}.$$

| depth $D$ | nodes per axis (about) | pairs per axis | memory of $V_s, y_s$ |
|---|---|---|---|
| 12 | 2,000 | 2 million | 50 MB |
| 14 | 8,000 | 33 million | 0.8 GB |
| 16 | 33,000 | 540 million | 13 GB |

The pairs grow like $4^D$, four times per extra level, so Algorithm 1 as written stops fitting in memory around depth 15, long before the data do. Up to depth 12 it is fine. (On Dec 3 we found that the all-pairs least squares gives the same answer as one regression of $\gamma_A$ on $z^A$ with an intercept, which needs one row per node instead of one per pair; that version grows like $2^D$. Worth knowing if you ever go past depth 13.)

### 1.4 The Monte Carlo reference (Section 6)

Each Monte Carlo point needs the Hessian of $f$ at one $x$: a fixed number of arithmetic operations (some tens), so time grows in proportion to the number of points $B$. numpy does roughly $10^8$ to $10^9$ simple operations per second, so $B = 10^7$ takes about a second and $B = 10^8$ some seconds.

**Choosing $B$.** The Monte Carlo error of each entry is $\mathrm{sd}/\sqrt B$, where sd is the standard deviation of that entry of $\nabla^2 f(x)$ over the square (Nathan's "root $B$" rate). Choose $B$ so this error is about ten times smaller than the smallest tree error you want to see: $B \approx (10\cdot \mathrm{sd}/\text{error})^2$. The sd is unknown before you start, so estimate it from a small first run (for example $B = 10^5$). If the reference is recomputed for each repetition (new $Q_1, Q_2$ each time), multiply by $R$.

**Memory.** Do not hold all $B$ points at once. In chunks of $10^6$ points, a chunk with a few temporary columns is under 100 MB; keep only the running sum of the Hessians (4 numbers) and of their squares (for the sd).

### 1.5 Your own midpoint tree (Section 7)

With midpoint splits nothing is sorted: the cell of a point at depth $K$ can be read off from its coordinates (e.g. `floor(x1 * 2**k)` along each axis), one pass over the data, about $n$ operations per depth level. The node means are then sums and counts per cell (`np.bincount`), another pass. So one tree costs a few passes over $n$ points, much cheaper than an sklearn fit, plus one integer column of cell labels (8 bytes per point, 80 MB at $n = 10^7$).

The part to watch is a Python `for` loop over the coarse cells: each iteration with a few numpy calls costs some tens of microseconds. $2^{10} = 1{,}024$ cells is instant; $2^{16} = 65{,}536$ cells is a few seconds per tree; $2^{20}$ cells is about a minute per tree, and then times $R$ and the number of sample sizes.

### 1.6 Your turn: the same check on your Mac
**What this chunk does.** Steps 2 and 3 of the box above, on your machine: time one sklearn fit at $n=10^6$ and one at $n=10^7$ (depth 12), print the ratio of the times, and the extra memory of the 10-million fit. Then fill in the table below with your numbers.

| | cloud machine (Dec 6) | your Mac |
|---|---|---|
| fit, $n = 10^6$, depth 12 | 2.5 s | |
| fit, $n = 10^7$, depth 12 | 33.8 s | |
| ratio (count predicts 11.7) | 13.5 | |
| extra memory of the fit, $n=10^7$ | 201 MB | |
| planned grid: sizes, depths, $R$ | | |
| predicted total time | | |
| predicted peak memory / RAM of the Mac | | |"""))
todo("time and memory of one sklearn fit at n = 1e6 and n = 1e7 (depth 12); ratio of the times")

# --------------------------------------------------------------------------- part I
cells.append(M(r"""---
# Part I. The quadratic case, redone

## 2. A random quadratic for each repetition
**What this chunk does.** A function that draws a new quadratic $f_r(x) = c_r + b_r^\top x + \tfrac12 x^\top Q_r x$ and a new data set from it. The choice of distribution for $Q_r$ (symmetric; for example random entries, or $Q_r = A A^\top$ for a positive definite one) is yours; write down which you chose, because it decides how large the true entries are and so how large the errors are next to them.

$$
\begin{array}{l}
\textbf{One repetition's data}\quad(\text{input: } n,\ \text{seed } r)\\[2pt]
Q_r \leftarrow \text{random symmetric } 2\times 2,\qquad b_r,\ c_r \leftarrow \text{random}\\
x_i \sim \text{Uniform}[0,1]^2,\quad i=1,\dots,n\\
y_i \leftarrow c_r + b_r^\top x_i + \tfrac12 x_i^\top Q_r x_i + \varepsilon_i\\
\textbf{return } X,\ y,\ Q_r\quad(\text{the true Hessian})
\end{array}
$$"""))
todo("draw_quadratic(seed) and make_data(n, seed) returning X, y, Q_true")

cells.append(M(r"""## 3. Repetitions over depth, starting at depth 2
**What this chunk does.** For each repetition: draw the function and the data once, fit one tree at the largest depth, cut it at every depth from 2 to 12 (Section 1.2: the same answer as separate fits, about 7 times faster), run Algorithm 1 at each depth, and store the **absolute** error of each entry. Only the errors are kept; the data are dropped before the next repetition (Section 1.1).

$$
\begin{array}{l}
\textbf{Repetitions}\quad(\text{input: sample sizes } \mathcal{N},\ \text{depths } 2,\dots,D_{\max},\ R\approx 20)\\[2pt]
\textbf{for } n \in \mathcal N:\\
\quad \textbf{for } r = 1,\dots,R:\\
\quad\quad X, y, Q_r \leftarrow \text{one repetition's data}(n, r)\\
\quad\quad T \leftarrow \text{tree fitted with maximum depth } D_{\max}\\
\quad\quad \textbf{for } D = 2,\dots,D_{\max}:\\
\quad\quad\quad \widehat Q \leftarrow \text{Algorithm 1 on } \operatorname{cut}(T, D)\\
\quad\quad\quad e_{n,r,D,(s,k)} \leftarrow \bigl|\widehat Q_{sk} - (Q_r)_{sk}\bigr|\quad\text{for each entry } (s,k)
\end{array}
$$

Things to decide before running:
- At depths 2 and 3 some rows may be unidentified (rank of $V_s$ below 2); in the Nov 25 runs this stopped from depth 4 on. Decide how a NaN repetition is counted and shown (for example: count them per depth and plot only the identified ones, saying how many).
- Every repetition has its own $Q_r$, so the entries differ in size between repetitions. Decide whether the plot shows the absolute error or the absolute error relative to $|(Q_r)_{sk}|$ (relative error is undefined if an entry is near 0)."""))
todo("the loop above; store the errors in an array errors[n, r, D, entry]")

cells.append(M(r"""## 4. The plot: absolute error against depth, with bars over repetitions
**What this chunk does.** One panel per entry of the Hessian (or the largest entry error), the error against depth from 2 to 12, one line per sample size up to $10^7$. The centre of each point and its bar are computed from the $R$ repetitions.

The repetitions are independent replications (new function, new data each time), not a bootstrap: nothing is resampled. Common choices for the bar, pick one and say it in the caption:
- mean $\pm$ standard error, $\bar e \pm s_e/\sqrt R$ (how well the **average** error is known);
- mean $\pm$ standard deviation, $\bar e \pm s_e$ (how much **one** run varies);
- median with the 10th and 90th percentiles (does not assume symmetry; absolute errors are skewed, since they cannot go below 0).

**For Nathan (he asked how the bars in the old plot were computed).** Your answer, about the Nov 25 notebook (Section 6(d) there shows the signed error averaged over 5 data sets with its standard error), and what the new bars are:

*Answer (Tony):*"""))
todo("the plot of absolute error against depth (2 to 12), one line per n, bars over the R repetitions")

# --------------------------------------------------------------------------- part II
cells.append(M(r"""---
# Part II. A non-quadratic function

## 5. The sigmoid blend of two quadratics
Nathan's function: two quadratics, joined smoothly along the line $x_1 + x_2 = 1$ (the line through $(\tfrac12,\tfrac12)$ at right angles to the vector $\mathbf 1$):

$$
f(x) = w(x)\, x^\top Q_1 x + \bigl(1-w(x)\bigr)\, x^\top Q_2 x,
\qquad w(x) = \sigma\bigl(k(\mathbf 1^\top x - 1)\bigr),
\qquad \sigma(t) = \frac{1}{1+e^{-t}} .
$$

Nathan wrote $\sigma(\mathbf 1^\top x - 1)$, which is $k = 1$. The factor $k$ (the steepness) is the dial for smoothness: as $k$ grows, $w$ approaches the indicator of $x_1+x_2 \ge 1$, the third derivatives of $f$ grow near that line, and $f$ approaches a function that has no Hessian on the line. That is how to test whether the estimate degrades as $f$ becomes "less smooth".

**Watch the factor.** Here the quadratics are $x^\top Q x$, without the $\tfrac12$ of Part I. The Hessian of $x^\top Q x$ (with $Q$ symmetric) is $2Q$, not $Q$.

**The target.** There is no longer one Hessian, so the target is its average over the square:

$$
\bar H \;=\; \int_{[0,1]^2} \nabla^2 f(x)\,dx \qquad(\text{the square has area } 1).
$$

For a quadratic, $\nabla^2 f$ is constant, so $\bar H$ is the Hessian itself: Part I is the special case.

**Derivation (Tony).** $\nabla^2 f(x)$ in closed form, by the product rule. Useful: $\sigma'(t) = \sigma(t)\bigl(1-\sigma(t)\bigr)$, $\nabla w = k\,\sigma'\,\mathbf 1$, $\nabla^2 w = k^2\sigma''\,\mathbf 1\mathbf 1^\top$.

*Your derivation:*

**What the next chunk does.** `f(X)` and `hessian_f(X)` for an array of points (shape $n\times 2$ in, $n$ and $n\times2\times2$ out), and a check of `hessian_f` against finite differences of `f` at a few random points, before anything depends on it."""))
todo("f(X, Q1, Q2, k), hessian_f(X, Q1, Q2, k), and a finite-difference check at a few points")

cells.append(M(r"""## 6. The reference value $\bar H$ by Monte Carlo
**What this chunk does.** Averages the closed-form Hessian over many uniform points, in chunks (Section 1.4), and reports the Monte Carlo standard error of each entry, so you know how many digits of the reference can be trusted.

$$
\begin{array}{l}
\textbf{Monte Carlo average Hessian}\quad(\text{input: } B \text{ points, chunk size } m)\\[2pt]
S \leftarrow 0_{2\times 2},\quad S_2 \leftarrow 0_{2\times 2}\\
\textbf{repeat } B/m \text{ times:}\\
\quad x_1,\dots,x_m \sim \text{Uniform}[0,1]^2\\
\quad S \leftarrow S + \textstyle\sum_j \nabla^2 f(x_j),\qquad S_2 \leftarrow S_2 + \sum_j \bigl(\nabla^2 f(x_j)\bigr)^{2}\ \ (\text{entrywise square})\\[2pt]
\widehat{\bar H} \leftarrow S/B,\qquad \mathrm{sd} \leftarrow \sqrt{S_2/B - \widehat{\bar H}^{\,2}},\qquad \text{MC error} \leftarrow \mathrm{sd}/\sqrt B
\end{array}
$$

Nathan's notes on this step: Monte Carlo error shrinks only like $1/\sqrt B$, so in two dimensions numerical quadrature (for example `scipy.integrate.dblquad`, or a fine grid rule) would get much closer to the exact value for the same work. Start with Monte Carlo because it is easy to write and check; quadrature can replace it later.

Questions to answer with the output:
- How does the MC error compare with the tree errors you expect (about 0.01 to 0.05 at $n = 2\times10^6$ in the quadratic case)? Is $B$ large enough?
- If $Q_1 = Q_2$, what must $\widehat{\bar H}$ be? (A free check of the code.)"""))
todo("mc_average_hessian(Q1, Q2, k, B, chunk) returning the estimate and its MC standard error; the Q1 = Q2 check")

# --------------------------------------------------------------------------- part III
cells.append(M(r"""---
# Part III. A tree of your own

## 7. The midpoint tree and a local estimate in each cell
No scikit-learn here and no data-dependent splits: every split is at the midpoint of its cell, so the tree is fixed in advance and only the node means come from the data. This removes the approximation error that data-driven splits would add (Nathan: a fitted tree may hardly split on one axis in some region, and then that region gives no estimate), so what is left is the error of the estimator itself.

$$
\begin{array}{l}
\textbf{Midpoint tree with local estimates}\quad(\text{input: data } (x_i,y_i),\ \text{coarse depth } K,\ \text{subtree depth } m)\\[4pt]
\text{root cell } [0,1]^2.\ \ \textbf{for } \text{each node } A \text{ at depth } j:\quad s_A \leftarrow \text{axis by depth (e.g. } x_1, x_2, x_1, \dots),\quad t_A \leftarrow \tfrac12\bigl(\ell^A_{s_A}+u^A_{s_A}\bigr)\\
\quad AL \leftarrow \{x\in A:\ x_{s_A}\le t_A\},\qquad AR \leftarrow \{x\in A:\ x_{s_A}>t_A\}\qquad(\text{names are L/R paths})\\[4pt]
\textbf{for } \text{each coarse cell } C \text{ at depth } K\ \ (2^K \text{ cells}):\\
\quad \text{the subtree of } C \text{ down to depth } K+m;\ \ \text{node means } \leftarrow \text{average of } y \text{ in each of its nodes}\\
\quad \widehat H_C \leftarrow \text{Algorithm 1 on that subtree, with root bounds } \ell^C, u^C\\
\quad a_C \leftarrow \text{area of } C\\[4pt]
\widehat{\bar H} \leftarrow \dfrac{\sum_C a_C\,\widehat H_C}{\sum_C a_C}\qquad(\text{area-weighted average})
\end{array}
$$

Questions to settle before coding (on paper, using Appendix A and B):
1. **The smallest subtree depth $m$.** Nathan wanted "the minimum depth so that the equations are defined". With the axis order $x_1, x_2, x_1, \dots$, list the internal nodes of a subtree of depth $m=2$ and their split axes. Which same-axis pairs exist? Is every entry of the $2\times 2$ Hessian identified (rank of $V_1$ and $V_2$)? If not, what is the smallest $m$ that works?
2. **The weights.** With midpoint splits, what is $a_C$ for every cell at depth $K$? What does the weighted average reduce to, and when (random splits, later) does the weighting start to matter?
3. **Points per node.** A subtree leaf holds about $n/2^{K+m}$ points. At $n = 10^7$, $m$ from question 1 and $K = 10$, how many is that? Nathan's question from the meeting: deeper cells shrink the Taylor remainder (it scales with the cube of the cell width) but hold fewer points. What shape do you expect for the error against $K$?

**What the next chunk does.** `cell_of(X, depth)` (the L/R path, or an integer label, of each point's cell at a given depth, computed from the coordinates) and the node means of every node by `np.bincount`; then `local_hessian(C)` (Algorithm 1 on the subtree of one cell) and `average_hessian(X, y, K, m)`. A first check: on data from a pure quadratic (Part I), every $\widehat H_C$ and the average should match the true Hessian up to noise."""))
todo("cell_of, node means by bincount, local_hessian, average_hessian; the pure-quadratic check")

cells.append(M(r"""## 8. The average Hessian against the reference
**What this chunk does.** The same repetition design as Section 3, now on the sigmoid blend: for each repetition draw $Q_1, Q_2$ (and the data), compute the reference $\bar H$ (Section 6), and for each coarse depth $K$ the estimate of Section 7; store $\bigl|\widehat{\bar H}_{sk} - \bar H_{sk}\bigr|$. Then the plot: absolute error against $K$, one line per sample size, bars over repetitions (same bar as Section 4), and a second figure with a few values of the steepness $k$.

$$
\begin{array}{l}
\textbf{for } k \in \text{steepness values},\ n \in \mathcal N,\ r = 1,\dots,R:\\
\quad Q_1, Q_2 \leftarrow \text{random};\quad \bar H \leftarrow \text{Monte Carlo reference};\quad X, y \leftarrow \text{data from } f\\
\quad \textbf{for } K = 0, 1, \dots, K_{\max}:\quad e_{k,n,r,K} \leftarrow \bigl|\widehat{\bar H}(X, y, K, m) - \bar H\bigr|\ \ (\text{entrywise})
\end{array}
$$

Before running, redo the count of Section 1 for this grid: number of trees $=|k\text{ values}|\times|\mathcal N|\times R$, each costing a few passes over $n$ points plus a loop over $2^K$ cells (Section 1.5), plus one Monte Carlo reference per $(k, r)$ (Section 1.4)."""))
todo("the repetition loop on the sigmoid blend; errors[k, n, r, K, entry]")
todo("the plots: error against K by n (one k), then by steepness k (one n)")

# --------------------------------------------------------------------------- conclusions + appendix
cells.append(M(r"""## 9. Conclusions (Tony)

**Part I (quadratic, depth from 2, repetitions, absolute error, $n$ up to $10^7$).**

**Part II (the average Hessian of the sigmoid blend and its reference value).**

**Part III (midpoint tree: error against coarse depth $K$, sample size and steepness).**

**Next steps (random splits, higher dimensions).**

""" + APPENDIX))

nb.cells = cells
nbf.write(nb, "dec3_nonquadratic_hessian.ipynb")
print("cells:", len(cells))
