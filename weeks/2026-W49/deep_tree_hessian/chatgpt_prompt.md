I am a statistics PhD student. I am estimating the Hessian of a function from the node means of a regression tree, and I want to work through the theory behind an experiment I ran. Please act as a tutor: check my reasoning, ask me to state my prediction before you show a derivation, and go one step at a time. Do not just give me conclusions. If one of my hypotheses is wrong, show me the line of algebra where it breaks.

## Setup

- Function: f(x) = c + b'x + (1/2) x'Qx on [0,1]^2, with Q = [[4, 1.5], [1.5, 3]], b = (-1, 2), c = 0.7. The true Hessian is Q.
- Data: n points, x uniform on [0,1]^2, y = f(x) + noise with sd 0.01.
- Tree: scikit-learn `DecisionTreeRegressor(max_depth=D)` fitted to (x, y). It chooses each split axis and threshold itself, so thresholds are not at box midpoints. The bounds of every node are rebuilt from the thresholds on its path, starting from [0,1]^2.

## Correction term

For a quadratic and a box with centre m and widths w1, w2, the mean of f over the box is

    mean = f(m) + (H11*w1^2 + H22*w2^2) / 24

Checked numerically: on the box [0.2,0.6] x [0.1,0.4] the correction is 0.037917, and with 10 million points the node mean minus f(centre) was 0.037914.

## Algorithm 1 (my estimator)

    For each internal node A of the fitted tree:
        read the split axis s_A, the fitted threshold t_A, the bounds l^A, u^A, the child means mu_L^A, mu_R^A
        slope:               gamma_A = (mu_R^A - mu_L^A) / ((u^A[s_A] - l^A[s_A]) / 2)
        effective location:  z^A[s_A] = (l^A[s_A] + t_A + u^A[s_A]) / 3      on the split axis
                             z^A[k]   = (l^A[k] + u^A[k]) / 2                on every other axis

    For each axis s:
        for every distinct pair A, B that both split on s:
            append (z^B - z^A)' to V_s and (gamma_B - gamma_A) to y_s
        if V_s has full column rank: row s of Q~ = least-squares solution of V_s q = y_s
        otherwise: row s is unidentified

    If every row is identified: Q^ = (Q~ + Q~') / 2

"Correction ignored" below means using (l + 2t + u)/4 on the split axis (midway between the two child centres) instead of (l + t + u)/3.

## My hypotheses, stated before the experiment

- H1. At large sample sizes the correction term, although only implicit in the node means, compounds as the tree gets deeper.
- H2. The more points, the better the estimate.
- H3. The error grows as the tree grows, because the box widths keep shrinking.

## Results

### A. Estimated Hessian against the truth, n = 2,000,000, one tree

True rows: [4.00 1.50] and [1.50 3.00].

| D | nodes splitting x1 / x2 | pairs for x1 / x2 | rank of V_1 / V_2 | estimated row 1 | estimated row 2 | largest abs error of Q^ |
|---|---|---|---|---|---|---|
| 2 | 1 / 2 | 0 / 1 | 0 / 1 | unidentified | unidentified | not reported |
| 4 | 4 / 11 | 6 / 55 | 2 / 2 | [4.0189 1.4961] | [1.5128 2.9962] | 0.0189 |
| 6 | 26 / 37 | 325 / 666 | 2 / 2 | [4.0150 1.4936] | [1.5105 2.9813] | 0.0187 |
| 8 | 104 / 151 | 5,356 / 11,325 | 2 / 2 | [3.9872 1.4927] | [1.5133 2.9938] | 0.0128 |
| 10 | 427 / 596 | 90,951 / 177,310 | 2 / 2 | [3.9996 1.5008] | [1.5222 3.0143] | 0.0143 |
| 12 | 1,761 / 2,334 | 1,549,680 / 2,722,611 | 2 / 2 | [4.0098 1.5058] | [1.5077 3.0359] | 0.0359 |

One pair by hand at depth 4 (A = RL, B = RR, both split x2): v = z^B - z^A = [0.500000, 0.001099]; gamma_B - gamma_A = 0.763446 from the tree's node means and 0.753297 from exact box means; v . (1.5, 3.0) = 0.753297.

### B. Correction term with no sampling noise

Boxes from 5 trees fitted at n = 2,000,000; node means replaced by exact box means. "Largest error" is the largest abs error over the four entries of Q~, averaged over the 5 trees.

| D | (a) mean correction term in a leaf | (b) correction ignored: largest error | (b) mean estimate [Q11 Q12 Q21 Q22] | (c) correction used: largest error |
|---|---|---|---|---|
| 4 | 4.48e-02 | 0.2501 | [4.2501 1.5811 1.5042 3.0026] | 6e-15 |
| 6 | 1.23e-02 | 0.1338 | [4.1338 1.5624 1.5019 3.0012] | 6e-15 |
| 8 | 3.40e-03 | 0.0880 | [4.0880 1.5413 1.5006 3.0005] | 4e-15 |
| 10 | 9.93e-04 | 0.0341 | [4.0341 1.5087 1.5002 3.0001] | 4e-15 |
| 12 | 3.06e-04 | 0.0124 | [4.0124 1.5025 1.5001 3.0000] | 9e-15 |

### C. Signed error with data, n = 2,000,000

Mean over 5 data sets of (estimated entry of Q~ - true), plus or minus its standard error.

| D | Q11 | Q12 | Q21 | Q22 |
|---|---|---|---|---|
| 6 | +0.0023 +/- 0.0050 | -0.0001 +/- 0.0014 | +0.0027 +/- 0.0053 | -0.0000 +/- 0.0034 |
| 8 | -0.0046 +/- 0.0038 | +0.0066 +/- 0.0028 | +0.0010 +/- 0.0062 | +0.0047 +/- 0.0078 |
| 10 | -0.0040 +/- 0.0035 | +0.0024 +/- 0.0033 | +0.0040 +/- 0.0057 | +0.0043 +/- 0.0039 |
| 12 | +0.0038 +/- 0.0016 | +0.0062 +/- 0.0015 | -0.0002 +/- 0.0042 | +0.0060 +/- 0.0056 |

### D. Error against n and D

5 data sets per n; every row was identified in all of them. The error of one data set is the largest abs error over the entries of Q^.

| n | D | points/leaf | median error | largest error |
|---|---|---|---|---|
| 125,000 | 6 | 1,953 | 0.0348 | 0.1111 |
| 125,000 | 8 | 488 | 0.0427 | 0.0849 |
| 125,000 | 10 | 122 | 0.0810 | 0.1112 |
| 125,000 | 12 | 30 | 0.0397 | 0.0495 |
| 500,000 | 6 | 7,812 | 0.0229 | 0.0326 |
| 500,000 | 8 | 1,953 | 0.0245 | 0.0452 |
| 500,000 | 10 | 488 | 0.0311 | 0.0407 |
| 500,000 | 12 | 122 | 0.0226 | 0.0290 |
| 2,000,000 | 6 | 31,250 | 0.0095 | 0.0182 |
| 2,000,000 | 8 | 7,812 | 0.0140 | 0.0241 |
| 2,000,000 | 10 | 1,953 | 0.0122 | 0.0176 |
| 2,000,000 | 12 | 488 | 0.0080 | 0.0276 |
| 8,000,000 | 6 | 125,000 | 0.0050 | 0.0057 |
| 8,000,000 | 8 | 31,250 | 0.0076 | 0.0154 |
| 8,000,000 | 10 | 7,812 | 0.0048 | 0.0118 |
| 8,000,000 | 12 | 1,953 | 0.0067 | 0.0087 |

Median leaf width at n = 2,000,000: 0.1032 (D=6), 0.0507 (D=8), 0.0255 (D=10), 0.0128 (D=12).

## What I want to work through with you

1. Derive the effective location: for a quadratic, show that gamma_A equals the derivative of f along the split axis at z^A. Why is it (l + t + u)/3 on the split axis and the box centre on the others? Where do the correction terms of the two children go?
2. From that, show that gamma_B - gamma_A = (z^B - z^A)' q_s exactly for any two nodes that split axis s, where q_s is row s of Q. Does that match column (c) of table B?
3. With (l + 2t + u)/4 instead, what error does each row of V_s q = y_s carry, in terms of the box and threshold? Why would the error of the least-squares solution over all pairs shrink with depth, as in column (b) of table B? Would it also shrink if only pairs of neighbouring deep nodes were used?
4. So is H1 right, wrong, or right only in some setting? My advisor expected the bias from the correction term to go to zero quickly as depth increases.
5. What is the noise in gamma_A in terms of the points in the two children and the width of A? In the least squares over all pairs, which pairs carry most of the information: far-apart shallow nodes or close deep nodes?
6. Table D: does the error fall like 1/sqrt(n)? Why does it barely change with depth, when I expected it to grow (H3)? What would I see if I used only the deepest nodes?
7. All pairs of n_s nodes are differences of only n_s slopes, so the rows of V_s are not independent. Does ordinary least squares on all pairs equal some simpler regression on the n_s nodes themselves? What does that say about weighting?
8. This function is exactly quadratic, so there is no approximation error for depth to remove. What should change for a non-quadratic function, where far-apart pairs no longer share one Hessian?

Start with question 1 and ask me for my own answer first.
