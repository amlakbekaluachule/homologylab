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

The [interactive demo](https://amlakbekaluachule.github.io/homologylab/) runs the same
algorithms in JavaScript: drag points around, grow the Rips complex with the ε slider, and
watch β₀/β₁, the barcode, and the persistence diagram update live.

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
                  Vietoris–Rips construction
  diagram.py      Diagram statistics; exact bottleneck & Wasserstein-1
  pointclouds.py  Seeded examples: circle, clusters, figure eight,
                  sphere, torus
tests/            pytest suite (see below)
examples/         run_examples.py — reproduces the results table
docs/             Interactive demo (GitHub Pages, zero build step)
```

## Testing

```bash
python -m pytest
```

The suite checks, among other things:

- **∂∘∂ = 0** for every standard complex;
- **known Betti numbers**: circle [1, 1], filled triangle [1, 0, 0], 2-sphere [1, 0, 1],
  torus [1, 2, 1], disjoint unions, and χ = Σ (−1)ᵏβₖ throughout;
- **hand-computed persistence**: a triangle loop born at 3, filled at 5 → H₁ pair (3, 5);
- **filtration consistency**: at several thresholds, Betti numbers of the subcomplex equal
  the number of persistence pairs alive at that scale;
- **geometry**: Rips on a circle / figure eight / clusters / sphere / torus recovers the
  expected long-lived classes at the expected scales;
- **diagram distances**: hand-computed bottleneck/Wasserstein values, diagonal matching,
  essential-class mismatch = ∞, and a measured stability bound under noise.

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
- **Essential classes** in thresholded filtrations mean "alive at the threshold", not
  "alive forever" — deaths beyond the threshold are not observed.
- The demo caps point clouds at 36 points and computes H₀/H₁ only, to stay interactive.

## Author

Built by [Amlakbekalu Achule](https://github.com/amlakbekaluachule) — Columbia University,
New York. Part of a portfolio spanning full-stack systems, AI/ML, and mathematical computing.

⭐ If this made persistent homology click for you, a star helps other people find it.
