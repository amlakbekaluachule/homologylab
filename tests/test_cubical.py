"""Tests for cubical persistence of images (homologylab.cubical).

The synthetic images are built so their topology is known by hand:
binary helpers put value 0.0 on the foreground and 1.0 on the
background, so the sublevel complex at threshold 0 *is* the foreground
complex, and the classes alive at 0 are its homology classes -- the
"essential" classes of that binary complex.  In the persistence pairs
of the full filtration those classes appear as pairs born at 0 and
dying at 1, when the background arrives and fills everything in; the
full grid itself is a solid rectangle (or block), hence contractible,
which the essential-pair counts at threshold +inf reflect.
"""

import math
from collections import Counter

import numpy as np
import pytest

from homologylab import PersistencePair, diagram_points, longest_lived, total_persistence
from homologylab.cubical import (
    CubicalCell,
    CubicalFiltration,
    annulus_mask,
    betti_at,
    binary_annulus,
    binary_disk,
    binary_ring,
    cell_boundary,
    cell_count,
    cell_counts,
    cell_dimension,
    cell_filtration_value,
    cell_vertices,
    cubical_filtration_values,
    cubical_persistence,
    decode_cell,
    encode_cell,
    enumerate_cells,
    euler_characteristic_at,
    gaussian_image,
    grayscale_ring,
    hollow_shell_3d,
    mask_to_image,
    solid_ball_3d,
    sublevel_cells,
    two_blobs,
    validate_image,
)
from homologylab.cubical import _betti_via_boundary_ranks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pairs_by_dim(pairs, dim):
    return sorted(
        [(p.birth, p.death) for p in pairs if p.dim == dim],
        key=lambda bd: (bd[0], bd[1]),
    )


def alive_pairs(pairs, threshold):
    """Pairs representing homology classes of the sublevel complex at t."""
    return [
        p
        for p in pairs
        if p.birth <= threshold and (p.is_essential or p.death > threshold)
    ]


def alive_counts(pairs, threshold, ndim):
    counts = [0] * ndim
    for pair in alive_pairs(pairs, threshold):
        if pair.dim < ndim:
            counts[pair.dim] += 1
    return counts


def essential_counts(pairs, ndim):
    counts = [0] * ndim
    for pair in pairs:
        if pair.is_essential and pair.dim < ndim:
            counts[pair.dim] += 1
    return counts


@pytest.fixture(scope="module")
def disk():
    return binary_disk((15, 15), (7, 7), 4)


@pytest.fixture(scope="module")
def ring():
    return binary_ring((15, 15), (7, 7), 4, width=3.0)


@pytest.fixture(scope="module")
def blobs():
    return two_blobs((15, 15), [(7, 3), (7, 11)], 2.5)


@pytest.fixture(scope="module")
def ball():
    return solid_ball_3d((11, 11, 11), (5, 5, 5), 4)


@pytest.fixture(scope="module")
def shell():
    return hollow_shell_3d((11, 11, 11), (5, 5, 5), 4)


# ---------------------------------------------------------------------------
# Elementary cubes: geometry and boundary
# ---------------------------------------------------------------------------

class TestCells:
    def test_vertex_cell(self):
        cell = CubicalCell((2, 3), ())
        assert cell_dimension(cell) == 0
        assert cell_vertices(cell) == [(2, 3)]
        assert cell_boundary(cell) == []

    def test_edge_cell(self):
        cell = CubicalCell((2, 3), (0,))
        assert cell_dimension(cell) == 1
        assert cell_vertices(cell) == [(2, 3), (3, 3)]
        assert sorted(cell_boundary(cell), key=lambda c: c.key) == [
            CubicalCell((2, 3), ()),
            CubicalCell((3, 3), ()),
        ]

    def test_square_cell(self):
        cell = CubicalCell((2, 3), (0, 1))
        assert cell_dimension(cell) == 2
        assert cell_vertices(cell) == [(2, 3), (2, 4), (3, 3), (3, 4)]
        boundary = cell_boundary(cell)
        assert len(boundary) == 4
        assert all(face.dim == 1 for face in boundary)
        # Lower/upper faces along each axis, written out by hand.
        assert set(boundary) == {
            CubicalCell((2, 3), (1,)),  # left edge
            CubicalCell((3, 3), (1,)),  # right edge
            CubicalCell((2, 3), (0,)),  # bottom edge
            CubicalCell((2, 4), (0,)),  # top edge
        }

    def test_cube_cell(self):
        cell = CubicalCell((1, 1, 1), (0, 1, 2))
        assert cell_dimension(cell) == 3
        assert len(cell_vertices(cell)) == 8
        boundary = cell_boundary(cell)
        assert len(boundary) == 6
        assert all(face.dim == 2 for face in boundary)

    def test_cell_vertex_count_is_two_to_the_dim(self):
        for shape in [(3, 3), (2, 2, 2)]:
            for cell in enumerate_cells(shape):
                assert len(cell_vertices(cell)) == 2 ** cell.dim
                assert len(cell_boundary(cell)) == 2 * cell.dim

    def test_axes_are_normalised(self):
        cell = CubicalCell((0, 0), (1, 0, 1))
        assert cell.axes == (0, 1)

    def test_invalid_cells_raise(self):
        with pytest.raises(ValueError):
            CubicalCell((), ())
        with pytest.raises(ValueError):
            CubicalCell((-1, 0), ())
        with pytest.raises(ValueError):
            CubicalCell((0, 0), (2,))

    def test_encode_decode_round_trip(self):
        for shape in [(3, 4), (2, 3, 2)]:
            for cell in enumerate_cells(shape):
                assert decode_cell(encode_cell(cell)) == cell

    @pytest.mark.parametrize("shape", [(2, 2), (3, 3), (4, 3), (2, 2, 2), (3, 2, 2)])
    def test_boundary_of_boundary_is_zero(self, shape):
        """d o d = 0: every twice-removed face occurs an even number of times."""
        for cell in enumerate_cells(shape):
            twice = Counter()
            for face in cell_boundary(cell):
                for subface in cell_boundary(face):
                    twice[subface] += 1
            assert all(count % 2 == 0 for count in twice.values()), cell
            # Stronger: the mod-2 sum is literally empty.
            mod2 = {c for c, count in twice.items() if count % 2 == 1}
            assert mod2 == set()


# ---------------------------------------------------------------------------
# Cell enumeration: hand-computed counts
# ---------------------------------------------------------------------------

class TestCellCounts:
    def test_3x3_grid_by_hand(self):
        # 9 vertices; edges: 3 rows * 2 horizontal + 3 cols * 2 vertical = 12;
        # squares: 2 * 2 = 4.
        assert cell_counts((3, 3)) == [9, 12, 4]
        assert sum(cell_counts((3, 3))) == 25

    def test_2x2x2_grid_by_hand(self):
        # 8 vertices; edges: 3 axes * 4 = 12; squares: 3 axis-pairs * 2 = 6;
        # one solid cube.
        assert cell_counts((2, 2, 2)) == [8, 12, 6, 1]
        assert sum(cell_counts((2, 2, 2))) == 27

    def test_nonsquare_grid_by_hand(self):
        # Shape (4, 3): 12 vertices; edges 3*3 + 4*2 = 17; squares 3*2 = 6.
        assert cell_counts((4, 3)) == [12, 17, 6]

    def test_single_row_counts(self):
        assert cell_counts((1, 5)) == [5, 4, 0]
        assert cell_counts((1, 1)) == [1, 0, 0]

    @pytest.mark.parametrize(
        "shape", [(2, 2), (3, 5), (5, 3), (4, 4), (2, 3, 4), (3, 3, 3), (1, 4)]
    )
    def test_counts_match_enumeration(self, shape):
        enumerated = Counter(cell.dim for cell in enumerate_cells(shape))
        for dim, expected in enumerate(cell_counts(shape)):
            assert enumerated.get(dim, 0) == expected
            assert cell_count(shape, dim) == expected

    def test_total_cell_count_formula(self):
        # Per axis, a coordinate is either a point (n choices) or a unit
        # interval (n - 1 choices): total cells = prod(2n - 1).
        for shape in [(3, 3), (4, 2), (2, 2, 2), (3, 4, 2)]:
            total = 1
            for side in shape:
                total *= 2 * side - 1
            assert sum(cell_counts(shape)) == total
            assert len(list(enumerate_cells(shape))) == total

    def test_enumerated_cells_are_valid_and_unique(self):
        for shape in [(3, 4), (2, 3, 3)]:
            cells = list(enumerate_cells(shape))
            assert len(set(cells)) == len(cells)
            for cell in cells:
                for vertex in cell_vertices(cell):
                    assert all(0 <= v < s for v, s in zip(vertex, shape))


# ---------------------------------------------------------------------------
# The lower-star filtration
# ---------------------------------------------------------------------------

class TestFiltration:
    def test_vertex_values_are_image_values(self):
        rng = np.random.default_rng(7)
        image = rng.random((4, 5))
        for cell, value in cubical_filtration_values(image):
            if cell.dim == 0:
                assert value == image[cell.lower]

    def test_cell_value_is_max_of_vertices(self):
        rng = np.random.default_rng(11)
        image = rng.random((5, 5))
        for cell in enumerate_cells(image.shape):
            expected = max(image[v] for v in cell_vertices(cell))
            assert cell_filtration_value(cell, image) == pytest.approx(expected)

    def test_entries_are_sorted(self):
        rng = np.random.default_rng(3)
        entries = cubical_filtration_values(rng.random((6, 4)))
        keys = [(value, cell.dim, cell.key) for cell, value in entries]
        assert keys == sorted(keys)

    def test_faces_precede_cofaces(self):
        rng = np.random.default_rng(5)
        entries = cubical_filtration_values(rng.random((5, 5)))
        position = {cell: i for i, (cell, _v) in enumerate(entries)}
        for cell, _value in entries:
            for face in cell_boundary(cell):
                assert position[face] < position[cell]

    @pytest.mark.parametrize("seed", [0, 1, 42])
    @pytest.mark.parametrize("shape", [(6, 6), (4, 7), (3, 4, 3)])
    def test_faces_never_enter_after_cofaces(self, seed, shape):
        """Filtration validity on random images: f(face) <= f(cell)."""
        rng = np.random.default_rng(seed)
        image = rng.random(shape)
        values = dict(cubical_filtration_values(image))
        for cell, value in values.items():
            for face in cell_boundary(cell):
                assert values[face] <= value

    def test_filtration_class_api(self):
        image = binary_disk((9, 9), (4, 4), 3)
        filtration = CubicalFiltration(image)
        assert filtration.shape == (9, 9)
        assert len(filtration) == sum(cell_counts((9, 9)))
        assert filtration.cells_at(0.0) == sublevel_cells(image, 0.0)
        pairs = filtration.persistence()
        assert pairs == cubical_persistence(image)
        assert filtration.cell_counts() == cell_counts((9, 9))


# ---------------------------------------------------------------------------
# Binary images in 2-D
# ---------------------------------------------------------------------------

class TestBinary2D:
    def test_disk_betti(self, disk):
        assert betti_at(disk, 0.0) == [1, 0]
        assert _betti_via_boundary_ranks(disk, 0.0) == [1, 0]

    def test_disk_full_filtration_essential_pairs(self, disk):
        pairs = cubical_persistence(disk)
        # The full grid is a solid rectangle: exactly one essential class,
        # in dimension 0, and no essential H1.
        assert essential_counts(pairs, 2) == [1, 0]
        assert sum(p.is_essential for p in pairs if p.dim == 0) == 1
        assert not any(p.is_essential for p in pairs if p.dim == 1)

    def test_ring_betti(self, ring):
        assert betti_at(ring, 0.0) == [1, 1]
        assert _betti_via_boundary_ranks(ring, 0.0) == [1, 1]

    def test_ring_has_one_loop_class(self, ring):
        pairs = cubical_persistence(ring)
        # One H1 class alive at 0: the loop of the ring, essential for the
        # foreground complex.  In the full filtration it is born at 0 and
        # dies at 1, when the background (including the hole) arrives.
        alive_h1 = [p for p in alive_pairs(pairs, 0.0) if p.dim == 1]
        assert len(alive_h1) == 1
        assert (alive_h1[0].birth, alive_h1[0].death) == (0.0, 1.0)
        assert pairs_by_dim(pairs, 1).count((0.0, 1.0)) == 1
        # No H1 class survives to the full rectangle.
        assert not any(p.is_essential for p in pairs if p.dim == 1)

    def test_annulus_variants(self):
        image = binary_annulus((17, 17), (8, 8), 2.5, 5.5)
        assert betti_at(image, 0.0) == [1, 1]
        mask = annulus_mask((17, 17), (8, 8), 2.5, 5.5)
        assert np.array_equal(mask_to_image(mask), image)

    def test_two_blobs(self, blobs):
        assert betti_at(blobs, 0.0) == [2, 0]
        pairs = cubical_persistence(blobs)
        # Two H0 classes alive at 0 -- one per blob.
        alive_h0 = [p for p in alive_pairs(pairs, 0.0) if p.dim == 0]
        assert len(alive_h0) == 2
        # They merge when the background connects them, at value 1:
        # one (0, 1) pair and the one essential pair of the full grid.
        assert pairs_by_dim(pairs, 0).count((0.0, 1.0)) == 1
        assert essential_counts(pairs, 2) == [1, 0]

    def test_betti_at_intermediate_thresholds(self, ring, blobs):
        # Below 0 nothing is present; at 1 the full grid is present.
        assert betti_at(ring, -0.5) == [0, 0]
        assert betti_at(ring, 1.0) == [1, 0]
        assert betti_at(blobs, 0.5) == [2, 0]
        assert betti_at(blobs, 1.0) == [1, 0]


# ---------------------------------------------------------------------------
# Binary images in 3-D
# ---------------------------------------------------------------------------

class TestBinary3D:
    def test_solid_ball_betti(self, ball):
        assert betti_at(ball, 0.0) == [1, 0, 0]
        assert _betti_via_boundary_ranks(ball, 0.0) == [1, 0, 0]

    def test_solid_ball_full_filtration(self, ball):
        pairs = cubical_persistence(ball)
        assert essential_counts(pairs, 3) == [1, 0, 0]

    def test_hollow_shell_betti(self, shell):
        betti = betti_at(shell, 0.0)
        assert betti == [1, 0, 1]
        assert betti[2] == 1  # one enclosed void
        assert betti[1] == 0  # no tunnels
        assert _betti_via_boundary_ranks(shell, 0.0) == [1, 0, 1]

    def test_hollow_shell_void_class(self, shell):
        pairs = cubical_persistence(shell)
        # Exactly one H2 class alive at 0: the void, essential for the
        # shell complex.  In the full filtration it is born at 0 and dies
        # at 1, when the interior voxels arrive and fill the void.
        alive_h2 = [p for p in alive_pairs(pairs, 0.0) if p.dim == 2]
        assert len(alive_h2) == 1
        assert (alive_h2[0].birth, alive_h2[0].death) == (0.0, 1.0)
        assert alive_counts(pairs, 0.0, 3) == [1, 0, 1]
        # The full block is contractible: only the H0 class is essential.
        assert essential_counts(pairs, 3) == [1, 0, 0]

    def test_smaller_ball_and_shell(self):
        small_ball = solid_ball_3d((9, 9, 9), (4, 4, 4), 3)
        assert betti_at(small_ball, 0.0) == [1, 0, 0]
        small_shell = hollow_shell_3d((9, 9, 9), (4, 4, 4), 3)
        assert betti_at(small_shell, 0.0) == [1, 0, 1]


# ---------------------------------------------------------------------------
# Grayscale lower-star persistence
# ---------------------------------------------------------------------------

class TestGrayscale:
    def test_ring_class_born_and_dies_at_known_values(self):
        """Ring at 0, background at 1, hole filled at 3: H1 pair (0, 3)."""
        image = grayscale_ring((15, 15), (7, 7), 4, width=3.0)
        pairs = cubical_persistence(image)
        h1 = pairs_by_dim(pairs, 1)
        assert (0.0, 3.0) in h1
        loop = longest_lived(pairs, dim=1)[0]
        assert (loop.birth, loop.death) == (0.0, 3.0)
        assert loop.persistence == 3.0
        # The loop is the *only* positive-persistence H1 class: every
        # other H1 pair is born and dies at a single value.
        positive = [(b, d) for b, d in h1 if d > b]
        assert positive == [(0.0, 3.0)]

    def test_ring_betti_along_filtration(self):
        image = grayscale_ring((15, 15), (7, 7), 4, width=3.0)
        assert betti_at(image, -0.5) == [0, 0]
        assert betti_at(image, 0.0) == [1, 1]  # the ring alone
        assert betti_at(image, 1.0) == [1, 1]  # background arrived, hole open
        assert betti_at(image, 2.999) == [1, 1]
        assert betti_at(image, 3.0) == [1, 0]  # hole filled exactly at 3

    def test_gaussian_wells_merge(self):
        image = gaussian_image((13, 13), [(6, 3), (6, 9)], sigma=1.5)
        # Deep in the wells there are two components; by 0 the whole
        # grid (all values are <= 0) is present and connected.
        assert betti_at(image, -0.5) == [2, 0]
        assert betti_at(image, 0.0) == [1, 0]
        pairs = cubical_persistence(image)
        assert essential_counts(pairs, 2) == [1, 0]

    def test_pairs_are_persistence_pairs_with_cell_encodings(self):
        image = grayscale_ring((11, 11), (5, 5), 3, width=3.0)
        pairs = cubical_persistence(image)
        assert pairs, "expected some pairs"
        for pair in pairs:
            assert isinstance(pair, PersistencePair)
            creator = decode_cell(pair.creator)
            assert creator.dim == pair.dim
            assert pair.birth <= pair.death
            if pair.destroyer is not None:
                destroyer = decode_cell(pair.destroyer)
                assert destroyer.dim == pair.dim + 1
                assert not pair.is_essential
        # Sorted by (dim, birth, death).
        keys = [(p.dim, p.birth, p.death) for p in pairs]
        assert keys == sorted(keys)

    def test_diagram_utilities_accept_the_pairs(self):
        image = grayscale_ring((11, 11), (5, 5), 3, width=3.0)
        pairs = cubical_persistence(image)
        points = diagram_points(pairs, dim=1)
        assert (0.0, 3.0) in points
        assert total_persistence(pairs, dim=1) >= 3.0

    def test_max_dim(self):
        image = binary_ring((13, 13), (6, 6), 4, width=3.0)
        pairs0 = cubical_persistence(image, max_dim=0)
        assert pairs0 and all(p.dim == 0 for p in pairs0)
        pairs1 = cubical_persistence(image, max_dim=1)
        assert any(p.dim == 1 and p.death == 1.0 for p in pairs1)
        with pytest.raises(ValueError):
            cubical_persistence(image, max_dim=-1)


# ---------------------------------------------------------------------------
# Consistency: pairs, Betti numbers, Euler characteristic
# ---------------------------------------------------------------------------

class TestConsistency:
    @pytest.mark.parametrize(
        "make",
        [
            lambda: binary_disk((13, 13), (6, 6), 3.5),
            lambda: binary_ring((13, 13), (6, 6), 4, width=3.0),
            lambda: two_blobs((13, 13), [(6, 3), (6, 9)], 2.0),
            lambda: solid_ball_3d((9, 9, 9), (4, 4, 4), 3),
            lambda: hollow_shell_3d((9, 9, 9), (4, 4, 4), 3),
            lambda: np.full((5, 6), 1.25),
        ],
    )
    def test_betti_at_infinity_equals_essential_counts(self, make):
        image = make()
        pairs = cubical_persistence(image)
        assert betti_at(image, math.inf) == essential_counts(pairs, image.ndim)

    @pytest.mark.parametrize("threshold", [-0.5, 0.0, 0.5, 1.0, 2.0])
    def test_betti_at_matches_boundary_ranks(self, ring, threshold):
        assert betti_at(ring, threshold) == _betti_via_boundary_ranks(ring, threshold)

    @pytest.mark.parametrize("threshold", [0.0, 1.0, 3.0])
    def test_betti_at_matches_ranks_grayscale(self, threshold):
        image = grayscale_ring((13, 13), (6, 6), 4, width=3.0)
        assert betti_at(image, threshold) == _betti_via_boundary_ranks(image, threshold)

    def test_betti_at_matches_ranks_random_image(self):
        rng = np.random.default_rng(2027)
        image = rng.integers(0, 3, size=(6, 6)).astype(float)
        for threshold in [-1.0, 0.0, 1.0, 2.0]:
            assert betti_at(image, threshold) == _betti_via_boundary_ranks(
                image, threshold
            )

    @pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
    def test_euler_characteristic_matches_betti(self, ring, threshold):
        betti = betti_at(ring, threshold)
        alternating = sum(((-1) ** k) * b for k, b in enumerate(betti))
        assert euler_characteristic_at(ring, threshold) == alternating


# ---------------------------------------------------------------------------
# Edge cases and input validation
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_constant_image(self):
        image = np.full((4, 5), 2.5)
        pairs = cubical_persistence(image)
        # Everything enters at 2.5; the complex is a solid rectangle.
        assert betti_at(image, 2.5) == [1, 0]
        assert betti_at(image, 2.4) == [0, 0]
        assert essential_counts(pairs, 2) == [1, 0]
        essential = [p for p in pairs if p.is_essential]
        assert len(essential) == 1 and essential[0].birth == 2.5
        # All other pairs have zero persistence.
        assert all(p.persistence == 0.0 for p in pairs if not p.is_essential)

    def test_single_pixel(self):
        image = np.array([[3.0]])
        pairs = cubical_persistence(image)
        assert len(pairs) == 1
        pair = pairs[0]
        assert pair.dim == 0 and pair.birth == 3.0 and pair.is_essential
        assert decode_cell(pair.creator) == CubicalCell((0, 0), ())
        assert betti_at(image, 3.0) == [1, 0]
        assert betti_at(image, 2.9) == [0, 0]

    def test_single_voxel(self):
        image = np.zeros((1, 1, 1))
        assert betti_at(image, 0.0) == [1, 0, 0]

    def test_single_row_and_column(self):
        row = np.array([[0.0, 1.0, 0.0, 1.0, 0.0]])
        # Three separated foreground vertices at threshold 0.
        assert betti_at(row, 0.0) == [3, 0]
        assert betti_at(row, 1.0) == [1, 0]
        column = row.T.copy()
        assert betti_at(column, 0.0) == [3, 0]

    def test_nonsquare_shapes(self):
        image = binary_disk((6, 14), (3, 7), 2.5)
        assert betti_at(image, 0.0) == [1, 0]
        tall = binary_ring((16, 9), (8, 4), 3, width=3.0)
        assert betti_at(tall, 0.0) == [1, 1]

    def test_integer_dtype_image(self):
        image = np.zeros((5, 5), dtype=int)
        assert betti_at(image, 0) == [1, 0]

    def test_invalid_ndim_raises(self):
        with pytest.raises(ValueError):
            cubical_persistence(np.zeros(5))
        with pytest.raises(ValueError):
            cubical_persistence(np.zeros((2, 2, 2, 2)))
        with pytest.raises(ValueError):
            betti_at(np.zeros((3,)), 0.0)

    def test_empty_image_raises(self):
        with pytest.raises(ValueError):
            cubical_persistence(np.zeros((0, 3)))
        with pytest.raises(ValueError):
            validate_image(np.zeros((0, 0)))

    def test_nan_image_raises(self):
        image = np.ones((3, 3))
        image[1, 1] = np.nan
        with pytest.raises(ValueError):
            cubical_persistence(image)

    def test_infinite_image_raises(self):
        # Regression (advanced scrutiny wave): validate_image used to
        # reject NaN only, so an infinite pixel value flowed into the
        # reduction and produced pairs born and dying at inf -- whose
        # persistence is NaN -- instead of an error.  Every other
        # module in the package rejects non-finite input; cubical now
        # does too, at every entry point that validates the image.
        for bad_value in (np.inf, -np.inf):
            image = np.ones((3, 3))
            image[1, 1] = bad_value
            with pytest.raises(ValueError):
                cubical_persistence(image)
            with pytest.raises(ValueError):
                CubicalFiltration(image)
            with pytest.raises(ValueError):
                betti_at(image, 0.0)
            with pytest.raises(ValueError):
                validate_image(image)

    def test_helper_validation(self):
        with pytest.raises(ValueError):
            binary_disk((4, 4, 4), (1, 1, 1), 2)  # 3-D shape for a 2-D helper
        with pytest.raises(ValueError):
            solid_ball_3d((5, 5), (2, 2), 2)  # 2-D shape for a 3-D helper
        with pytest.raises(ValueError):
            two_blobs((9, 9), [(4, 4)], 2)  # needs exactly two centers
        with pytest.raises(ValueError):
            hollow_shell_3d((9, 9, 9), (4, 4, 4), 2, thickness=2.0)  # no void
        with pytest.raises(ValueError):
            binary_disk((9, 9), (4, 4), -1)  # negative radius
        with pytest.raises(ValueError):
            binary_ring((9, 9), (4, 4), 3, width=0)  # non-positive width
        with pytest.raises(ValueError):
            binary_annulus((9, 9), (4, 4), 5, 2)  # inner > outer
