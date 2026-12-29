<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0a0e1a,50:134e4a,100:5b21b6&height=190&section=header&text=HomologyLab&fontSize=64&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Simplicial%20complexes%20%26%20persistent%20homology%20from%20scratch&descAlignY=60&descSize=17" width="100%" alt="HomologyLab"/>

[![Live Demo](https://img.shields.io/badge/▶_Live_Demo-Topology_Playground-2dd4bf?style=for-the-badge)](https://amlakbekaluachule.github.io/homologylab/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy only](https://img.shields.io/badge/Dependencies-NumPy_only-013243?style=for-the-badge&logo=numpy&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![Stars](https://img.shields.io/github/stars/amlakbekaluachule/homologylab?style=for-the-badge&color=fbbf24)](https://github.com/amlakbekaluachule/homologylab/stargazers)

**How many holes does your data have — and at what scale do they appear and disappear?**

[Live demo](https://amlakbekaluachule.github.io/homologylab/) · [Quick start](#quick-start) · [The mathematics](#the-mathematics) · [Results](#results-from-actual-runs) · [Limits](#limits--honest-scope)

</div>

---

HomologyLab is a computational-topology engine built from first principles: simplicial
complexes, boundary matrices over GF(2), Betti numbers, Vietoris–Rips filtrations, and
persistent homology via the standard matrix-reduction algorithm — plus exact bottleneck
and Wasserstein-1 distances between persistence diagrams. No topology library underneath;
the only dependency is NumPy.

The [interactive demo](https://amlakbekaluachule.github.io/homologylab/) runs a
JavaScript port of the Rips engine (not the Python code itself, and not the
cubical/alpha/Mapper modules below): drag points around, grow the Rips complex with
the ε slider, and watch β₀/β₁, the barcode, and the persistence diagram update live.

Beyond Rips, the library implements four more pieces of the TDA toolkit from
scratch: **cubical persistence** for 2D/3D image data, the **alpha complex**
(Delaunay-based, 2D), **persistence statistics** (landscapes, images, silhouette,
general p-Wasserstein distances), and the **Mapper algorithm**.

A later wave added three more: **representative cycles** for persistence pairs
(the actual GF(2) chain born at a pair's creator and killed by its destroyer),
**positive-definite diagram kernels** (landscape L2 and persistence-image
Gaussian, with Gram matrices), and a **streaming/chunked Rips construction**
that processes edges and cliques in bounded blocks and reproduces the batch
filtration exactly. Input validation was also hardened: non-finite point
coordinates, NaN filtration values, negative `max_dim` and negative/NaN
thresholds now raise clean `ValueError`s instead of silently corrupting pairs,
and bottleneck/Wasserstein-1 are verified against brute-force matching
enumeration on hundreds of seeded random diagrams in the test suite.

A third wave added four more, each with its approximation stated
rather than hidden: the **witness complex** (maxmin landmarks;
diagrams verified against full Rips within stated bottleneck
tolerances), the **DTM filtration** (distance-to-measure weighting;
H₀ bottleneck to the clean diagram drops 4.46 → 0.79 on the seeded
outlier configuration), the **sliced Wasserstein** distance and
kernel (PSD for the p = 1 form; a pinned counterexample for p = 2),
and **vineyard-lite** (diagram-point trajectories along a path of
clouds, chained from optimal matchings). Details in the sections
below.

## Quick start

```bash
git clone https://github.com/amlakbekaluachule/homologylab.git
cd homologylab
pip install -r requirements.txt
python examples/run_examples.py   # reproduce every number below
python -m pytest                  # full test suite
```

```python
from homologylab import pointclouds, persistence_pairs, longest_lived, torus_grid

# Betti numbers of a triangulated torus: [1, 2, 1]
print(torus_grid(4, 4).betti_numbers())

# The loop in a circle of 20 points: born 0.313, dies 1.782
pairs = persistence_pairs(pointclouds.circle(20), max_dim=1)
loop = longest_lived(pairs, dim=1)[0]
print(loop.birth, loop.death)
```

## The mathematics

A **simplicial complex** is a collection of simplices (vertices, edges, triangles,
tetrahedra, …) closed under taking faces. The **boundary operator** ∂ₖ sends each
k-simplex to the sum of its (k−1)-dimensional faces; over GF(2) signs vanish and ∂ becomes
a 0/1 matrix. The fundamental identity ∂∘∂ = 0 says boundaries have no boundary, and the
**k-th Betti number**

$$\beta_k = \dim\ker\partial_k - \dim\operatorname{im}\partial_{k+1}
= n_k - \operatorname{rank}\partial_k - \operatorname{rank}\partial_{k+1}$$

counts k-dimensional holes: β₀ components, β₁ loops, β₂ voids. The Euler characteristic
χ = Σ (−1)ᵏ nₖ = Σ (−1)ᵏ βₖ ties the combinatorics to the topology.

**Persistent homology** adds a scale parameter. In the **Vietoris–Rips filtration** of a
point cloud, a simplex enters at its diameter (largest pairwise distance). As the scale ε
grows, homology classes are *born* and *die*; the reduction algorithm pairs each creator
simplex with its destroyer, giving a **persistence pair** (birth, death) per class.
Long-lived pairs are the shape's real features; short-lived pairs are sampling noise.
Diagrams are compared with the **bottleneck** and **Wasserstein-1** distances (exact,
via bipartite matching / the Hungarian algorithm with diagonal matching), and summarised
by total persistence and persistence entropy.

Implementation notes: GF(2) columns are Python-integer bitsets; the persistence reduction
uses the Chen–Kerber **clearing optimisation**; Rips cliques are grown from the threshold
graph so sparse filtrations stay cheap. `max_dim` is the highest homology dimension of
interest — simplices up to dimension `max_dim + 1` are built, because a k-class is killed
by a (k+1)-simplex.

## Beyond Rips: cubical, alpha, statistics, Mapper

**Cubical persistence** (`homologylab.cubical`) treats an image as a grid of
elementary cubes — vertices, edges, squares, cubes — filtered by the lower-star
rule (a cell enters at the maximum of its vertices' values). The same GF(2)
reduction, with the clearing optimisation, produces persistence pairs for 2D
and 3D data: a binary ring has Betti numbers [1, 1], a solid 3D ball [1, 0, 0],
a two-voxel-thick spherical shell [1, 0, 1] — all asserted in the tests. (One
honest subtlety, documented in the module: a one-voxel-thin sampled sphere
surface does *not* enclose a void in the vertex model, because the surface
steps diagonally across unit squares; the shell builder uses a two-voxel
shell, which does.)

**Alpha complex** (`homologylab.alpha`) builds the 2D Delaunay triangulation
from scratch (Bowyer–Watson; brute-force empty-circumcircle enumeration as a
documented fallback for near-degenerate insertions) and filters Delaunay
simplices by their alpha values: Gabriel edges at half length, acute triangles
at their circumradius, obtuse triangles at half their longest edge. By the
nerve lemma the alpha complex has the homotopy type of the union of balls of
the same radius, so its persistence is the geometry's, at a fraction of the
Rips simplex count. On points on a circle it finds the loop born at half the
chord length and dying at exactly the circumradius 1.0.

**Persistence statistics** (`homologylab.statistics`) turns diagrams into
functional summaries: Bubenik **landscapes** (with exact tent evaluation, not
just grid sampling), the **silhouette**, **persistence images** in
birth–persistence coordinates (Adams et al.), **Betti curves**, and the general
**p-Wasserstein distance** with Lq ground metric, computed exactly with the
Hungarian algorithm on the diagonal-augmented cost matrix. Hand-computed
values (a single interval's landscape norm is √(2/3); the (0,2)-vs-(0,4)
Wasserstein distances) are asserted in the tests.

**Mapper** (`homologylab.mapper`) implements the Mapper algorithm: filter
functions (height, PCA projection, eccentricity, k-NN density, radial), an
overlapping interval cover of the filter range, single-linkage clustering
(union-find, from scratch) inside each preimage, and the nerve graph of the
resulting clusters. On a circle with the height filter it recovers a graph
with cycle rank exactly 1 — the loop — and on a figure eight, cycle rank 2.

## Representative cycles, kernels, and streaming Rips

**Representative cycles** (`Filtration.persistence_with_representatives()`,
`representative_cycle(filtration, pair)`): the reduction is rerun tracking both
the reduced boundary column R and the transformation column V over GF(2). A
finite pair's representative is the support of R of its destroyer — a genuine
cycle (it is a boundary of V, so ∂ of it vanishes), containing the creator,
killed exactly by the destroyer; an essential pair's is the support of V of
its creator; H₀ pairs return the creator vertex. On a 20-point circle the H₁
representative is exactly the 20 ring edges forming a single loop, and the
tests verify the algebra (boundary zero, not a boundary before death, a
boundary once the destroyer enters) on random filtrations.

**Diagram kernels** (`statistics.landscape_kernel`, `statistics.persistence_image_kernel`,
`statistics.gram_matrix`): the landscape kernel is the L2 inner product of two
diagrams' landscapes — positive-definite because it is an inner product under
the landscape feature map, with k(A, A) = ‖λ_A‖₂². The persistence-image kernel
is a Gaussian (RBF) kernel on persistence-image vectors computed on a shared
pixel grid — positive-definite as a Gaussian kernel on a vector representation,
with k(A, A) = 1. Tests assert symmetric PSD Gram matrices on random diagrams.

**Streaming Rips** (`stream_rips_blocks`, `rips_filtration_streaming`): edges
are enumerated and threshold-tested one block at a time (never materialising
the full edge list), adjacency accumulates block by block, and higher cliques
are buffered and yielded in blocks of at most `chunk_size`. The resulting
filtration and persistence pairs are *identical* to the batch path, tested
down to `chunk_size=1` on circles, two circles, Gaussian clusters, random
clouds, and a duplicates-containing cloud. Measured on this machine
(noisy circle, max_dim=2, median of 5 construction runs / 3 full runs):

| n points | simplices | batch construction | streaming construction (chunk 512) | batch + persistence | streaming + persistence |
|---:|---:|---:|---:|---:|---:|
| 25 | 15,275 | 0.103s | 0.108s | 0.187s | 0.199s |
| 40 | 102,090 | 0.872s | 0.935s | 2.417s | 2.553s |

So streaming trades roughly 6% speed for bounded block-by-block memory —
worth it when the edge list itself is the problem, not a free speedup.
(The batch constructor separately got faster in the same wave: clique
diameters are computed incrementally instead of rescanning every pair of
every new clique — noisy circle with 40 points, construction only, median
of 5: max_dim=1 0.184s → 0.054s, max_dim=2 1.475s → 0.775s, identical
simplex counts and pairs.)

## Witness complex

**Witness complex** (`maxmin_landmarks`, `witness_filtration`,
`witness_persistence`): for clouds too large for Rips over every point,
pick a small landmark set by greedy farthest-point (maxmin) sampling and
let every data point *witness* simplices of landmarks: a simplex enters
at `min over witnesses w of max_{v in sigma} d(w, v)`, the smallest
radius at which some data point is simultaneously that close to all of
its vertices. The value is sandwiched by the simplex diameter
(`diam/2 <= value <= diam`, since landmarks are their own witnesses),
so the witness filtration interleaves with the Rips filtration on the
landmarks — an approximation, stated as one. The test suite measures
the approximation against the full Rips diagram of the whole cloud:
H₀ agrees exactly on the all-landmark circle configurations tested,
H₁ to bottleneck ≤ 0.45, with the loop's death systematically early
(a witness inside the loop sees the surrounding landmarks sooner than
Rips fills across), and a 14-landmark summary of a noisy 40-point
circle recovers its long H₁ bar within bottleneck 0.35 in both
dimensions. Those are empirical tolerances for the tested
configurations, not a theorem about arbitrary clouds.

## Distance-to-measure (DTM) filtration

**DTM filtration** (`distance_to_measure`, `dtm_filtration`,
`dtm_persistence`): the distance-to-measure of Chazal–Cohen-Steiner–
Merigot smooths the distance to the cloud — DTM(x) is the root-mean-
square distance to the k nearest cloud points — and the DTM filtration
is the Rips filtration weighted by it: a vertex enters at its own DTM
value, a simplex at the max of its diameter and its vertices' DTM
values. Gross outliers have large DTM, so they are born near the scale
at which they join instead of sitting isolated from scale 0. Measured
on the seeded configuration in the test suite (a noisy 30-point
circle plus three gross outliers, k = 5): the bottleneck distance to
the clean cloud's Rips diagram in H₀ drops from 4.46 (plain Rips on
the contaminated cloud) to 0.79 (DTM), while H₁ is comparable either
way (0.21) — the win is H₀ robustness, stated as exactly that. DTM at
a cloud point is leave-one-out (the point is excluded from its own
neighbour list), documented in the module.

## Sliced Wasserstein distance and kernel

**Sliced Wasserstein** (`statistics.sliced_wasserstein`,
`statistics.sliced_wasserstein_kernel`, and `gram_matrix(...,
kernel='sliced')`): the sliced distance of Carrière–Cuturi–Oudot
projects both diagrams (diagonally augmented, so cardinalities match)
onto lines at angles πj/M and averages the exact 1D Wasserstein
distances of the sorted projections — a quadrature over directions,
not the Hungarian distance, and the module says so. Two exact ties to
the Hungarian distance are pinned by tests: SW(A, A) = 0, and for a
single point against the empty diagram SW₂ equals the exact diagonal
cost (d − b)/2 *exactly* for any M ≥ 3. The kernel is the p = 1
Laplace form `exp(−SW₁ / 2σ²)`, which Carrière–Cuturi–Oudot prove
positive-definite; Gram matrices over seeded random diagram sets are
verified PSD numerically (smallest eigenvalue ≥ −1e-8). The p = 2
Gaussian form is included as a similarity but is *not* PSD in
general — the suite pins a concrete counterexample (smallest
eigenvalue ≈ −0.013) instead of hiding it.

## Vineyard-lite

**Vineyards** (`vineyard`, `Vineyard`, `Trajectory`,
`VineyardEvent`): given a path of point clouds (same points, moved),
compute each step's Rips diagram and chain optimal matchings between
consecutive diagrams — Hungarian, on the same diagonal-augmented
L∞ cost matrix as the exact distances — into trajectories of
diagram points, flagging every trajectory start/end as a birth/death
event. Essential points are matched separately in birth order;
zero-persistence points are not tracked (they are diagonal noise),
and `min_persistence` raises that floor. It is *lite*, and the
module says why: a true vineyard updates the filtration under point
transpositions, while this chains independent matchings, which can
swap identities when two points cross. On the seeded test path (one
point of a 16-gon moved radially outward in steps of 0.04) the
loop's trajectory is alive at all 8 steps and its largest
single-step move is 0.027 — below the 0.04 the point itself moved,
as stability promises; a one-step teleport instead flags the moved
point's old H₀ bar as a death and its new long bar as a birth,
while the H₁ loop survives as one trajectory.

## Benchmark: Rips persistence vs cloud size

`python benchmarks/benchmark_rips.py` (median of 3 runs after a warm-up,
`time.perf_counter`, full pipeline — filtration construction plus GF(2)
reduction — on noisy-circle samples, measured on a shared 1.5-vCPU VM, so
treat the times as indicative, not as a spec):

| n points | simplices (max_dim=1) | time | simplices (max_dim=2) | time |
|---:|---:|---:|---:|---:|
| 10 | 175 | 0.001s | 385 | 0.004s |
| 15 | 575 | 0.005s | 1,940 | 0.048s |
| 20 | 1,350 | 0.024s | 6,195 | 0.105s |
| 25 | 2,625 | 0.025s | 15,275 | 0.465s |
| 30 | 4,525 | 0.108s | 31,930 | 0.791s |
| 40 | 10,700 | 0.195s | 102,090 | 3.535s |
| 50 | 20,875 | 0.689s | 251,175 | 13.457s |

The simplex count grows as O(n^(d+2)) for a dense filtration, and the table
shows the consequence honestly: max_dim=2 is comfortable to ~30 points and
painful by 50. Thresholded filtrations and the alpha complex exist precisely
to push past this.

## Results from actual runs

Every number below is printed by `python examples/run_examples.py` (seeded, reproducible).

| Input | What the engine finds |
|---|---|
| Torus grid triangulation (4×4) | f-vector (16, 48, 32), χ = 0, Betti numbers **[1, 2, 1]** |
| Circle, 20 points | One H₁ loop **(0.313, 1.782)**; every other H₁ class has zero persistence |
| Noisy circle, 40 points | Dominant loop **(0.702, 1.644)**; next H₁ bar persists only 0.014 |
| Two clusters, 30 points | Clusters merge at ε = **2.376**, vs within-cluster scales ≤ 0.82 → β₀ = 2 in between |
| Figure eight, 40 points | Two equal loops **(0.220, 0.751)** — the two lobes |
| Sphere sample, 60 points | H₂ void born at **1.124**, still alive at threshold 1.2 |
| Torus sample, 120 points | Two H₁ loops born **0.904** and **1.066**; H₂ void **(1.417, 1.579)** |
| Circle vs two clusters (H₁ diagrams) | Bottleneck **0.735**, Wasserstein-1 **0.743** — genuinely different shapes |
| Circle + Gaussian noise σ = 0.03 | Bottleneck distance **0.097** — stability of persistence, measured |

## What's inside

```
homologylab/
  gf2.py          GF(2) linear algebra (bitset columns, rank)
  complex.py      SimplicialComplex, boundary matrices, Betti numbers,
                  standard complexes (sphere, torus, octahedron, …)
  filtration.py   Filtration, persistence by matrix reduction (clearing),
                  representative cycles, Vietoris–Rips construction,
                  streaming/chunked Rips construction
  diagram.py      Diagram statistics; exact bottleneck & Wasserstein-1
  cubical.py      Cubical complexes and lower-star persistence for
                  2D/3D images, synthetic image builders
  alpha.py        Delaunay triangulation (Bowyer–Watson) and the
                  alpha complex filtration in 2D
  statistics.py   Landscapes, silhouette, persistence images, Betti
                  curves, general p-Wasserstein distances, diagram
                  kernels (landscape L2, persistence-image Gaussian,
                  sliced Wasserstein) and Gram matrices
  mapper.py       Mapper: filter functions, interval covers,
                  single-linkage clustering, nerve graphs
  witness.py      Witness complex: maxmin landmark selection and the
                  witness filtration for large point clouds
  dtm.py          Distance-to-measure and the DTM-weighted Rips
                  filtration (outlier-robust persistence)
  vineyards.py    Vineyard-lite: optimal-matching trajectories of
                  diagram points along a path of point clouds, with
                  birth/death events and continuity reports
  pointclouds.py  Seeded examples: circle, clusters, figure eight,
                  two circles, annulus, sphere, torus
tests/            pytest suite (see below)
examples/         run_examples.py — reproduces the results table
benchmarks/       benchmark_rips.py — the scaling table above
docs/             Interactive demo (GitHub Pages, zero build step);
                  a JS port of the Rips engine only, not of the
                  cubical/alpha/statistics/Mapper modules
```

## Testing

```bash
python -m pytest
```

391 tests, all passing. The suite checks, among other things:

- **∂∘∂ = 0** for every standard complex;
- **known Betti numbers**: circle [1, 1], filled triangle [1, 0, 0], 2-sphere [1, 0, 1],
  torus [1, 2, 1], disjoint unions, and χ = Σ (−1)ᵏβₖ throughout;
- **hand-computed persistence**: a triangle loop born at 3, filled at 5 → H₁ pair (3, 5);
- **filtration consistency**: at several thresholds, Betti numbers of the subcomplex equal
  the number of persistence pairs alive at that scale;
- **geometry**: Rips on a circle / figure eight / clusters / sphere / torus recovers the
  expected long-lived classes at the expected scales;
- **diagram distances**: hand-computed bottleneck/Wasserstein values, diagonal matching,
  essential-class mismatch = ∞, and a measured stability bound under noise;
- **cubical**: cell counts computed by hand, ∂∘∂ = 0 on every cell, disk [1, 0] /
  ring [1, 1] / 3D ball [1, 0, 0] / 3D shell [1, 0, 1], a grayscale ring whose
  H₁ pair is born and dies at exactly the constructed values;
- **alpha**: empty-circumcircle property, Euler triangle count 2n − 2 − h and
  hull-area tiling of the Delaunay triangulation, alpha-vs-Rips H₀ merge scales
  (equal up to the radius/diameter factor of 2), the circle loop dying at the
  circumradius;
- **statistics**: hand-computed landscape/silhouette values, persistence-image
  mass conservation, Wasserstein self-distance 0, symmetry, agreement with
  Wasserstein-1 at (p=1, q=∞), and the p→∞ bottleneck limit on a tiny example;
- **Mapper**: circle → cycle rank 1, figure eight → cycle rank 2, line/arc →
  cycle rank 0, two clusters → two components, cover-overlap arithmetic;
- **extended validation**: torus / sphere / two disjoint circles / figure
  eight / noisy annulus persistence structure, plus measured bottleneck
  stability under bounded point perturbations (≤ 2·√2·δ, as the theorem
  predicts);
- **scrutiny**: empty/single/duplicate/collinear clouds, clean errors for
  non-finite inputs and bad `max_dim`/`threshold`, deterministic
  tie-breaking under input shuffling, bottleneck/Wasserstein-1 vs
  brute-force matching enumeration on 200 seeded random diagrams, and
  Betti numbers from pairs vs brute-force GF(2) ranks on random clouds;
- **representative cycles**: boundary zero, contains the creator, not a
  boundary before death (never, for essential pairs), and the circle /
  annulus H₁ representatives forming a single geometric loop;
- **kernels**: symmetric PSD Gram matrices, landscape self-kernel =
  squared landscape norm, Cauchy–Schwarz, image-kernel unit diagonal;
- **streaming**: streamed filtrations and pair multisets identical to
  the batch path on five cloud types, down to `chunk_size=1`;
- **cross-validation**: independent routes to the same quantity checked
  against each other — alpha H₀ deaths are exactly half the Rips H₀
  deaths on seeded random clouds, the 3×3-grid alpha diagram and the
  unit-square Rips loop are pinned to hand-computed values, pairs
  reproduce `complex_at` Betti numbers on integer-lattice clouds with
  heavy ties and duplicates, the general p-Wasserstein distance agrees
  with brute-force matching enumeration for several (p, q), witness
  simplex values lie in the proved interleaving window [diam/2, diam],
  and the optimised matching internals (below) agree with the plain
  textbook algorithms on medium diagrams;
- **degenerate inputs, second wave**: cubical persistence now rejects
  infinite image values (it used to emit pairs born and dying at `inf`,
  whose persistence is NaN), and DTM handles a single point (DTM 0 by
  convention, one essential H₀ pair) and an empty cloud (clean error)
  instead of failing with a nonsensical neighbour-count bound;
- **matching performance**: bottleneck's decision problem is
  Hopcroft–Karp over precomputed adjacency and the Hungarian scan is
  NumPy-vectorised for matrices of order ≥ 32.  Measured on the
  development machine: one bottleneck call on a ~900-order augmented
  matrix dropped from ~30 s to ~1.5 s, and the whole suite from
  ~450 s to ~31 s, with the slowest single test going from ~130 s
  to ~6 s.

The demo's JavaScript engine is headless-checked against the same invariants
(Betti numbers vs alive pairs on every preset, circle/figure-eight loop detection).

## Limits — honest scope

- **Coefficients are GF(2) only.** No integer homology, so torsion (e.g. in ℝP² or the
  Klein bottle) is invisible; Betti numbers are GF(2) Betti numbers.
- **Scale.** Bitset reduction handles roughly 10⁴–10⁵ simplices comfortably. Dense Rips
  filtrations grow combinatorially — pass a `threshold`, as the examples do. This is a
  teaching/research engine, not a Ripser replacement.
- **Diagram distances are exact but cubic** in the number of diagram points (Hungarian
  algorithm); fine for the diagram sizes here, not for 10⁵-point diagrams.
- **Alpha complex is 2D only**, with floating-point predicates (tolerances, no exact
  arithmetic); cocircular degeneracies are handled by counting on-circle points as
  *on*, not inside, and duplicate points are rejected with an error.
- **Mapper output is parameter-dependent** — filter, cover resolution/overlap, and
  clustering scale all change the graph; the tests fix one parameter set per dataset
  and say so. The eps=None default is a documented heuristic, not a principle.
- **Essential classes** in thresholded filtrations mean "alive at the threshold", not
  "alive forever" — deaths beyond the threshold are not observed.
- **The witness complex is an approximation**: its filtration interleaves with Rips on
  the landmarks (factor 2 in scale), and the bottleneck tolerances in the tests are
  empirical measurements on the tested configurations, not a theorem.
- **The sliced Wasserstein kernel is PSD only for p = 1**; the p = 2 Gaussian form has
  a pinned counterexample and should not feed solvers that assume a PSD kernel.
- **Vineyard-lite chains independent optimal matchings**; when two diagram points
  cross, identities can swap. It is a tracker, not a filtration-update vineyard.
- The demo caps point clouds at 36 points and computes H₀/H₁ only, to stay interactive.

## Author

Built by [Amlakbekalu Achule](https://github.com/amlakbekaluachule) — Columbia University,
New York. Part of a portfolio spanning full-stack systems, AI/ML, and mathematical computing.

⭐ If this made persistent homology click for you, a star helps other people find it.
