import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from vorflow.blueprint import ConceptualMesh
from vorflow.engine import MeshGenerator
from vorflow._features import split_polygon
import vorflow.tessellator as tessellator_module
from vorflow.tessellator import VoronoiTessellator
from vorflow.utils import boundary_connectivity_report, build_connectivity, grid_to_mfusg_disu


class DummyMeshGenerator:
    def __init__(self, nodes, tags, zones_gdf):
        self.nodes = nodes
        self.node_tags = tags
        self.zones_gdf = zones_gdf


def _build_conceptual_mesh():
    cm = ConceptualMesh()
    box = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    cm.add_polygon(box, zone_id=42)
    return cm


def _plain_barrier_tessellator():
    cm = _build_conceptual_mesh()
    cm.add_line(
        LineString([(0.75, 0), (0.75, 1)]),
        line_id="barrier",
        resolution=1.0,
        is_barrier=True,
    )
    cm.generate()
    mesh_gen = DummyMeshGenerator(nodes=np.empty((0, 2)), tags=[], zones_gdf=cm.clean_polygons)
    return VoronoiTessellator(mesh_gen, cm), cm.clean_lines.iloc[0].geometry


def test_close_domain_slits_removes_seams_and_keeps_vertices():
    # Cookie-cut zones leave the union with a zero-width hole and parts that meet only along a seam.
    slit_hole = Polygon([(0, 0), (4, 0), (4, 2), (0, 2)], [[(1, 1), (3, 1 + 1e-13), (3, 1)]])
    seam_part = Polygon([(4 + 1e-14, 0), (6, 0), (6, 2), (4 + 1e-14, 2)])
    domain = shapely.MultiPolygon([slit_hole, seam_part])

    closed = tessellator_module._close_domain_slits(domain)

    assert closed.geom_type == "Polygon" and not closed.interiors
    assert closed.area == pytest.approx(12.0)
    assert closed.symmetric_difference(box(0, 0, 6, 2)).area < 1e-9
    assert closed.hausdorff_distance(box(0, 0, 6, 2)) < 1e-9
    # Every vertex left is one of the input's, not a roundoff copy of it.
    input_vertices = set(map(tuple, shapely.get_coordinates(domain)))
    assert set(map(tuple, shapely.get_coordinates(closed))) <= input_vertices


def test_close_domain_slits_leaves_a_domain_without_slits_unchanged():
    domain = Polygon([(0, 0), (200, 0), (200, 200), (0, 200)], [[(50, 50), (60, 50), (60, 60)]])

    assert tessellator_module._close_domain_slits(domain) is domain


@pytest.mark.slow
def test_grid_keeps_the_domain_boundary_exact():
    # Closing slits moved every boundary vertex by roundoff, so a line drawn
    # along the domain edge (x = 0) no longer met any cell.
    cm = ConceptualMesh()
    cm.add_polygon(box(0, 0, 200, 200), zone_id=1, resolution=10)
    cm.add_point(Point(100, 100), point_id="well", resolution=2)
    mg = MeshGenerator(background_lc=10, conceptual_mesh=cm)
    mg.generate()
    grid = VoronoiTessellator(mg, cm).generate()

    assert grid.total_bounds.tolist() == [0.0, 0.0, 200.0, 200.0]
    assert grid.geometry.intersects(LineString([(0, 0), (0, 200)])).any()


def _clip_frame(cells, generators):
    return gpd.GeoDataFrame(
        {"node_id": np.arange(len(cells)), "x": [g[0] for g in generators], "y": [g[1] for g in generators]},
        geometry=cells,
    )


def test_clip_to_domain_keeps_a_covered_cell_that_intersection_loses(monkeypatch):
    # GEOS 3.14 intersected a cell that a domain with a 4e-12 sliver hole fully covers into a LineString.
    domain = box(0, 0, 4, 2)
    cells = [box(0, 0, 1, 1), box(3, 1, 5, 3)]
    intersection = shapely.intersection

    def lossy_intersection(a, b, **kwargs):
        pieces = np.array(intersection(a, b, **kwargs), dtype=object)
        pieces[0] = LineString([(0, 0), (1, 1)])
        return pieces

    monkeypatch.setattr(tessellator_module.shapely, "intersection", lossy_intersection)
    clipped = tessellator_module._clip_to_domain(_clip_frame(cells, [(0.5, 0.5), (3.5, 1.5)]), domain)

    assert clipped.geometry.iloc[0].equals(cells[0])
    assert clipped.geometry.iloc[1].area == pytest.approx(1.0)


def test_clip_to_domain_warns_when_a_cell_with_its_generator_inside_is_lost(monkeypatch):
    domain = box(0, 0, 4, 2)
    cells = [box(3, 1, 5, 3)]
    monkeypatch.setattr(tessellator_module.shapely, "intersection", lambda a, b, **kwargs: np.array([Point(4, 2)]))

    with pytest.warns(UserWarning, match="lost 1 cell"):
        tessellator_module._clip_to_domain(_clip_frame(cells, [(3.5, 1.5)]), domain)


def test_clip_to_domain_warns_when_a_cell_with_its_generator_on_the_boundary_is_lost(monkeypatch):
    # A generator on a slanted edge can test as just outside the domain by roundoff.
    domain = Polygon([(0, 0), (3, 0), (0, 7)])
    generator = (0.7, 7.0 - 7.0 * 0.7 / 3.0)
    assert not shapely.intersects(domain, Point(generator))
    cells = [box(0.2, 4.9, 1.2, 5.9)]
    monkeypatch.setattr(tessellator_module.shapely, "intersection", lambda a, b, **kwargs: np.array([Point(0.2, 4.9)]))

    with pytest.warns(UserWarning, match="lost 1 cell"):
        tessellator_module._clip_to_domain(_clip_frame(cells, [generator]), domain)


@pytest.mark.slow
def test_node_on_a_polygonised_hole_vertex_keeps_its_cell():
    # Fuzz case 149: Qhull returned a node's cell, at a vertex of a polygonised hole with a UTM offset,
    # with three near-coincident vertices out of order. The ring crossed itself, and the invalid cell
    # was dropped without a warning, leaving a gap of 0.09% of the domain.
    square_with_hole = shapely.from_wkt(
        "POLYGON ((0 0, 0 2.128642845508457, 2.128642845508457 2.128642845508457, "
        "2.128642845508457 0, 0 0), (0.9456124990914114 1.3916865080097216, "
        "0.9039352981909929 1.454060847049055, 0.8415609591516595 1.4957380479494735, "
        "0.767985409667358 1.510373134678655, 0.6944098601830563 1.4957380479494735, "
        "0.6320355211437229 1.454060847049055, 0.5903583202433045 1.3916865080097216, "
        "0.5757232335141229 1.31811095852542, 0.5903583202433045 1.2445354090411185, "
        "0.632035521143723 1.182161070001785, 0.6944098601830564 1.1404838691013666, "
        "0.767985409667358 1.125848782372185, 0.8415609591516595 1.1404838691013666, "
        "0.903935298190993 1.182161070001785, 0.9456124990914114 1.2445354090411185, "
        "0.960247585820593 1.31811095852542, 0.9456124990914114 1.3916865080097216))"
    )
    cm = ConceptualMesh()
    cm.add_polygon(translate(square_with_hole, 603698.3659436753, 1700226.9461342595),
                   zone_id=1, resolution=0.187152851766405)
    polys, lines, points = cm.generate()
    mg = MeshGenerator(background_lc=0.187152851766405, verbosity=0)
    mg.generate(polys, lines, points)

    grid = VoronoiTessellator(mg, cm).generate()

    domain = shapely.union_all(polys.geometry.to_numpy())
    assert set(np.asarray(mg.node_tags, dtype=np.int64)) <= set(grid["node_id"])
    assert domain.difference(shapely.union_all(grid.geometry.to_numpy())).area < 1e-9 * domain.area


@pytest.mark.slow
def test_zones_overhanging_the_domain_lose_no_cells():
    # Fuzz case 66: the cookie-cut zones overhang the domain polygon, and their union carried roundoff
    # slits that dropped a fully covered cell (0.04% of the area) and split others along a seam, which
    # broke the MFUSG export ("Centres must lie on opposite sides of the shared face").
    cm = ConceptualMesh()
    cm.add_polygon(shapely.from_wkt(
        "POLYGON ((707.8171713013712 1256.8154133818819, 509.38719578475093 2167.3960044846585, "
        "361.30183440750034 3092.407445374673, 683.8132508300083 3624.485715630085, "
        "2278.9538122697886 4501.929830679173, 3922.2791548812697 2624.123455160941, "
        "707.8171713013712 1256.8154133818819))"), zone_id=1, resolution=310.04995695889556)
    cm.add_polygon(shapely.from_wkt(
        "POLYGON ((2445.454842801927 1855.7144392388266, 2146.5987642541936 2853.414296097322, "
        "151.19905053720345 2255.7021390018554, 450.05512908493677 1258.0022821433597, "
        "2445.454842801927 1855.7144392388266))"), zone_id=2, resolution=61.44363850514341, z_order=1)
    cm.add_polygon(shapely.from_wkt(
        "POLYGON ((451.42571161748265 3851.8313499106816, -145.43927314813618 2829.068561365194, "
        "1900.0863039428386 1635.3385918339563, 2496.9512887084575 2658.101380379444, "
        "451.42571161748265 3851.8313499106816))"), zone_id=3, resolution=131.5819756549956, z_order=2)
    polys, lines, points = cm.generate()
    mg = MeshGenerator(background_lc=310.04995695889556, verbosity=0)
    mg.generate(polys, lines, points)

    grid = VoronoiTessellator(mg, cm).generate()

    domain = shapely.union_all(polys.geometry.to_numpy())
    assert len(grid) == len(mg.nodes)
    assert abs(grid.geometry.area.sum() - domain.area) < 1e-9 * domain.area
    grid_to_mfusg_disu(grid, 10.0, 0.0)


def test_generate_uses_the_mesh_generator_state_captured_at_construction():
    # A mesh generator re-run after the tessellator was built must not mix its new barrier
    # sites and circles with the captured nodes.
    cm = _build_conceptual_mesh()
    clean_polys, _, _ = cm.generate()
    nodes = np.array([[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]])
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=np.arange(1, 5), zones_gdf=clean_polys)
    tessellator = VoronoiTessellator(mesh_gen, cm)

    mesh_gen.node_is_site = np.array([True, False])
    mesh_gen.barrier_circles = (np.array([[0.5, 0.5]]), np.array([1.0]))
    mesh_gen.barrier_lines = gpd.GeoDataFrame(
        {"feature_id": [0], "is_barrier": [True]}, geometry=[LineString([(0.5, 0), (0.5, 1)])]
    )
    grid = tessellator.generate()

    assert len(grid) == 4
    assert tessellator.n_barrier_mirrors == 0


def test_enforce_barriers_preserves_uint64_ids_and_split_fragments():
    """Catches coercion of newly assigned barrier-fragment IDs to float."""
    tessellator, barrier = _plain_barrier_tessellator()
    original_id = 2**64 - 2
    grid = gpd.GeoDataFrame(
        {"node_id": np.array([original_id], dtype=np.uint64), "x": [0.5], "y": [0.5]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
    )

    result = tessellator._enforce_barriers(grid)

    assert result["node_id"].dtype == np.dtype("uint64")
    assert result["node_id"].is_unique
    assert set(result["node_id"]) == {original_id, original_id + 1}
    assert result.loc[result["node_id"] == original_id, "geometry"].iloc[0].area == pytest.approx(0.75)
    assert result.loc[result["node_id"] == original_id + 1, "geometry"].iloc[0].area == pytest.approx(0.25)
    assert result.geometry.area.sum() == pytest.approx(1.0)
    assert not result.geometry.crosses(barrier).any()


def _barrier_tessellator(line, **line_kwargs):
    """Return a tessellator whose conceptual mesh holds one barrier line in a 2 x 1 box."""
    cm = ConceptualMesh()
    cm.add_polygon(Polygon([(0, 0), (2, 0), (2, 1), (0, 1)]), zone_id=1)
    cm.add_line(line, line_id="barrier", resolution=1.0, is_barrier=True, **line_kwargs)
    cm.generate()
    mesh_gen = DummyMeshGenerator(nodes=np.empty((0, 2)), tags=[], zones_gdf=cm.clean_polygons)
    return VoronoiTessellator(mesh_gen, cm)


def _two_cell_grid():
    """Return two unit cells sharing the face x=1."""
    return gpd.GeoDataFrame(
        {"node_id": np.array([1, 2], dtype=np.int64), "x": [0.5, 1.5], "y": [0.5, 0.5]},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(1, 0), (2, 0), (2, 1), (1, 1)]),
        ],
    )


def test_raw_voronoi_keeps_bounded_cells_with_their_tags():
    tessellator, _ = _plain_barrier_tessellator()
    inner = np.array([[0.4, 0.5], [0.6, 0.5], [0.5, 0.4], [0.5, 0.6]])
    ghosts = np.array([[-5.0, -5.0], [6.0, -5.0], [6.0, 6.0], [-5.0, 6.0], [0.5, 0.5]])
    tags = np.array([11, 12, 13, 14], dtype=np.uint64)

    raw = tessellator._build_raw_voronoi(np.vstack([inner, ghosts]), tags)

    # Only the inner four cells and the untagged centre node are bounded.
    assert raw["node_id"].tolist() == [11, 12, 13, 14, -1]
    assert raw[["x", "y"]].to_numpy().tolist() == np.vstack([inner, ghosts[-1:]]).tolist()
    assert raw.geometry.is_valid.all()
    assert shapely.contains_xy(raw.geometry.to_numpy(), raw["x"].to_numpy(), raw["y"].to_numpy()).all()


def test_enforce_barriers_leaves_cells_whose_face_lies_on_the_barrier():
    """Guards against splitting cells whose face merely lies on the barrier."""
    tessellator = _barrier_tessellator(LineString([(1, 0), (1, 1)]), densify=False)

    result = tessellator._enforce_barriers(_two_cell_grid())

    assert sorted(result["node_id"]) == [1, 2]
    assert result.geometry.area.tolist() == pytest.approx([1.0, 1.0])


def test_enforce_barriers_cuts_straddle_width_barrier_crossing_a_cell():
    """Catches straddle-width barriers being skipped where a cell still straddles them."""
    line = LineString([(0.25, 0), (0.25, 1)])
    tessellator = _barrier_tessellator(line, straddle_width=0.1, densify=False)

    result = tessellator._enforce_barriers(_two_cell_grid())

    assert sorted(result["node_id"]) == [1, 2, 3]
    kept = result[result["node_id"] == 1].iloc[0]
    fragment = result[result["node_id"] == 3].iloc[0]
    assert kept.geometry.area == pytest.approx(0.75)
    assert (kept["x"], kept["y"]) == (0.5, 0.5)
    assert fragment.geometry.area == pytest.approx(0.25)
    assert fragment["x"] == pytest.approx(0.125)
    assert not result.geometry.crosses(line).any()


def test_enforce_barriers_keeps_id_on_piece_holding_the_generator():
    """Catches the node_id moving to a larger piece that does not hold the generator."""
    line = LineString([(0.25, 0), (0.25, 1)])
    tessellator = _barrier_tessellator(line, densify=False)
    grid = _two_cell_grid()
    grid.loc[0, "x"] = 0.1

    result = tessellator._enforce_barriers(grid)

    kept = result[result["node_id"] == 1].iloc[0]
    assert kept.geometry.area == pytest.approx(0.25)
    assert kept["x"] == 0.1
    assert result[result["node_id"] == 3].iloc[0].geometry.area == pytest.approx(0.75)


def test_enforce_barriers_merges_small_fragment_into_cell_on_its_side():
    """Catches a curved barrier's bulge across a face becoming a sliver cell of its own."""
    line = LineString([(1, 0), (0.9, 0.5), (1, 1)])
    tessellator = _barrier_tessellator(line, densify=False)

    result = tessellator._enforce_barriers(_two_cell_grid())

    assert sorted(result["node_id"]) == [1, 2]
    areas = result.set_index("node_id").geometry.area
    assert areas[1] == pytest.approx(0.95)
    assert areas[2] == pytest.approx(1.05)
    assert result.geometry.is_valid.all()
    assert not any(tessellator_module._straddled_pieces(cell, line) for cell in result.geometry)


def test_split_pieces_keep_area_where_barrier_runs_along_a_face():
    """Catches split() dropping a piece where the barrier follows a cell face to roundoff."""
    # A straddle pair's face on a curved barrier: the barrier bends at the
    # cell vertex and runs along the faces either side of it.
    cell = Polygon([
        (57.96922267793483, 11.86440677966101), (57.48847447458607, 9.36193501881629),
        (55.011979711113504, 10.297986205530755), (55.174633511821476, 13.730206996037758),
        (57.92501721293334, 14.299737684624162),
    ])
    line = LineString([
        (57.16349866562289, 8.950243290450704), (57.643613623698016, 10.169491525423728),
        (57.96922267793483, 11.864406779661017), (57.938457036682884, 13.559322033898304),
        (57.66593350278956, 14.756695707921759),
    ])

    pieces = tessellator_module._straddled_pieces(cell, line)

    assert sum(piece.area for piece in pieces) == pytest.approx(cell.area, rel=1e-12)
    assert len(pieces) == 3


# A concave cell and a line along one of its faces that also crosses it elsewhere.
CONCAVE_CELL = Polygon([
    (4.38755871478095, 0.2568094135379396), (2.0844799182138574, 4.162560863453968),
    (3.624149175332758, 7.817295210199983), (0.7911025413816832, 3.7256001111932013),
    (-3.7993376679090556, 0.9431159852047083), (-6.417242983949582, -1.475049949591957),
    (-3.4694873419533043, -1.8432297548417786), (-2.245400807851747, -5.853295978870595),
    (1.8709668332094105, -5.079460366170127), (2.752543672478097, -6.383995518112183),
    (7.243788623389592, -4.24630449562825), (4.349371241970599, -0.5340123274645189),
])
LINE_ALONG_CONCAVE_FACE = LineString([
    (11.296795104482229, -11.460444936210145), (-4.824756471487422, 15.879815213202054),
])


def test_enforce_barriers_keeps_area_of_concave_cell_cut_along_a_face(monkeypatch):
    """Catches a split that loses area being used without a warning (a gap in the grid)."""
    grid = gpd.GeoDataFrame({"node_id": [0], "x": [0.0], "y": [-1.0]}, geometry=[CONCAVE_CELL])
    tessellator = VoronoiTessellator.__new__(VoronoiTessellator)
    monkeypatch.setattr(tessellator, "_barrier_lines", lambda: [(LINE_ALONG_CONCAVE_FACE, False)])

    result = tessellator._enforce_barriers(grid)

    assert len(result) > 1
    assert result.geometry.area.sum() == pytest.approx(CONCAVE_CELL.area, rel=1e-9)


def test_split_that_loses_area_raises_and_blocks_fragment_merge(monkeypatch):
    """Catches incomplete pieces being returned, or a failed split read as 'no barrier here'."""
    left, right = box(0, 0, 1, 1), box(1, 0, 1.1, 1)
    barrier = LineString([(1, -1), (1, 2)])
    geometries = np.array([left], dtype=object)
    monkeypatch.setattr(tessellator_module, "split_polygon", lambda poly, line: [box(0, 0, 0.5, 1)])

    with pytest.raises(tessellator_module.SplitAreaError):
        tessellator_module._straddled_pieces(left, barrier)
    tree = shapely.STRtree(geometries)
    assert tessellator_module._fragment_merge(right, geometries, tree, [barrier]) is None


@pytest.mark.parametrize('poly, line, areas', [
    # The hole is a face of the linework but not a piece.
    (Polygon(box(0, 0, 4, 4).exterior, [box(1, 1, 3, 3).exterior]), LineString([(2, -1), (2, 5)]), [6, 6]),
    # Along an edge to within roundoff, then through the cell.
    (box(0, 0, 2, 2), LineString([(0, 0), (2, 1e-16), (0, 2)]), [2, 2]),
    # Stops inside, so nothing is cut.
    (box(0, 0, 2, 2), LineString([(-1, 1), (1, 1)]), [4]),
])
def test_split_polygon_pieces(poly, line, areas):
    """Catches holes returned as pieces, or GEOS 3.15's split raising on a line along an edge."""
    pieces = split_polygon(poly, line)

    # Roundoff slivers along the edge are allowed; callers drop them.
    assert sorted(piece.area for piece in pieces if piece.area > 1e-9) == pytest.approx(areas)


def test_straddled_pieces_merge_cut_point_into_nearby_cell_vertex():
    """Catches split() leaving a zero-length edge where a barrier passes through a cell vertex."""
    vertex = (1.0, 1.0)
    cell = Polygon([(0, 0), (2, 0), (2, 1.5), vertex, (0, 1.2)])
    direction = np.array([1.0, 1.7]) / np.hypot(1.0, 1.7)
    # The barrier misses the vertex by roundoff, as on a Voronoi vertex of a straddle pair.
    start = np.array(vertex) - 3 * direction + [3e-14, 0.0]
    line = LineString([start, start + 6 * direction])

    pieces = tessellator_module._straddled_pieces(cell, line)

    assert len(pieces) == 2
    assert sum(piece.area for piece in pieces) == pytest.approx(cell.area)
    for piece in pieces:
        coords = np.asarray(piece.exterior.coords)
        assert np.hypot(*np.diff(coords, axis=0).T).min() > 1e-9
        assert tuple(vertex) in {tuple(c) for c in coords}


def test_merge_close_vertices_keeps_cell_whose_hole_collapses(caplog):
    """Catches GEOS raising for the whole grid when merging collapses one cell's hole to a point."""
    # Coordinate scale 20, so vertices within 2e-11 merge.
    holed = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(5, 5), (5 + 1e-12, 5), (5, 5 + 1e-12)]])
    # A near-duplicate vertex that should still be merged away.
    plain = Polygon([(10, 0), (20, 0), (20, 5), (20, 5 + 1e-12), (20, 10), (10, 10)])
    grid = gpd.GeoDataFrame({"node_id": [0, 1]}, geometry=[holed, plain])

    vorflow_logger = logging.getLogger("vorflow")
    old_propagate = vorflow_logger.propagate
    vorflow_logger.propagate = True
    try:
        with caplog.at_level("WARNING", logger="vorflow.tessellator"):
            result = tessellator_module._merge_close_vertices(grid)
    finally:
        vorflow_logger.propagate = old_propagate

    assert result.geometry.iloc[0].equals_exact(holed, 0)
    assert len(result.geometry.iloc[1].exterior.coords) == len(plain.exterior.coords) - 1
    assert "  -> Kept 1 cells unmerged: merging close vertices made them invalid" in caplog.messages


def test_merge_close_vertices_keeps_cell_that_collapses_entirely():
    """Catches GEOS 3.15 turning a cell smaller than the merge tolerance into an empty polygon."""
    tiny = Polygon([(5, 5), (5 + 1e-12, 5), (5, 5 + 1e-12)])
    # Sets the coordinate scale to 20, so vertices within 2e-11 merge.
    large = Polygon([(10, 0), (20, 0), (20, 10), (10, 10)])
    grid = gpd.GeoDataFrame({"node_id": [0, 1]}, geometry=[tiny, large])

    result = tessellator_module._merge_close_vertices(grid)

    assert result.geometry.iloc[0].equals_exact(tiny, 0)


@pytest.mark.parametrize('piece', [
    # A sliver at a cell vertex, narrower than the snap tolerance (4e-8 here).
    Polygon([(10, 10), (10 - 1e-8, 10), (10, 10 - 1e-8)]),
    # A piece with a hole narrower than the snap tolerance.
    Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(5, 5), (5 + 1e-8, 5), (5, 5 + 1e-8)]]),
])
def test_snap_to_cell_vertices_keeps_piece_whose_ring_collapses(piece):
    """Catches GEOS raising when snapping collapses a ring of a split piece to two points."""
    cell = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])

    # GEOS 3.13 raises on the collapsed ring, 3.15 drops it, and 3.11 leaves it as is.
    assert tessellator_module._snap_to_cell_vertices(piece, cell).equals(piece)


def test_enforce_barriers_retains_cell_and_logs_warning_when_split_fails(monkeypatch, caplog):
    """Catches removing a cell when Shapely raises while splitting it."""
    tessellator, _ = _plain_barrier_tessellator()
    grid = gpd.GeoDataFrame(
        {"node_id": np.array([7], dtype=np.uint64), "x": [0.5], "y": [0.5]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
    )

    def raise_split_error(*args, **kwargs):
        raise RuntimeError("split failed")

    monkeypatch.setattr(tessellator_module, "split_polygon", raise_split_error)
    vorflow_logger = logging.getLogger("vorflow")
    old_propagate = vorflow_logger.propagate
    vorflow_logger.propagate = True
    try:
        with caplog.at_level("WARNING", logger="vorflow.tessellator"):
            result = tessellator._enforce_barriers(grid)
    finally:
        vorflow_logger.propagate = old_propagate

    assert result.equals(grid)
    assert "Warning: Failed to split cell 7: split failed" in caplog.messages


def test_voronoi_clips_to_domain_and_assigns_zones():
    cm = _build_conceptual_mesh()
    clean_polys, _, _ = cm.generate()

    nodes = np.array(
        [
            [0.2, 0.2],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.8, 0.8],
        ]
    )
    tags = [1, 2, 3, 4]

    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)

    tessellator = VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True)
    grid = tessellator.generate()

    assert not grid.empty
    assert grid["zone_id"].nunique() == 1
    assert grid["zone_id"].iloc[0] == 42

    domain = clean_polys.iloc[0].geometry
    assert grid.geometry.apply(lambda cell: cell.intersects(domain)).all()

    assert set(grid["node_id"]) == set(tags)
    assert "centroid_x" in grid.columns
    assert "centroid_y" in grid.columns


def test_voronoi_assigns_equal_priority_shared_border_nodes_by_zone_index(monkeypatch):
    cm = ConceptualMesh()
    cm.add_polygon(Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]), zone_id="left", z_order=0)
    cm.add_polygon(Polygon([(1, 0), (2, 0), (2, 1), (1, 1)]), zone_id="right", z_order=0)
    clean_polys, _, _ = cm.generate()

    nodes = np.array([[0.5, 0.5], [1.0, 0.5], [1.5, 0.5], [1.0, 0.25]])
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)

    def reversed_shared_border_matches(points, zones, how, predicate):
        records = []
        for _, point in points.iterrows():
            records.extend(
                [
                    {
                        "node_id": point["node_id"],
                        "geometry": point.geometry,
                        "index_right": 1,
                        "zone_id": "right",
                        "z_order": 0,
                    },
                    {
                        "node_id": point["node_id"],
                        "geometry": point.geometry,
                        "index_right": 0,
                        "zone_id": "left",
                        "z_order": 0,
                    },
                ]
            )
        return gpd.GeoDataFrame(records, geometry="geometry", crs=points.crs)

    monkeypatch.setattr(gpd, "sjoin", reversed_shared_border_matches)
    grid = VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True).generate()

    shared_border_zones = grid.loc[grid["node_id"].isin([2, 4]), "zone_id"]
    assert shared_border_zones.tolist() == ["left", "left"]


def test_boundary_centering_default_matches_clip_mode():
    cm = _build_conceptual_mesh()
    clean_polys, _, _ = cm.generate()

    nodes = np.array(
        [
            [0.0, 0.25],
            [0.0, 0.75],
            [0.5, 0.25],
            [0.5, 0.75],
            [1.0, 0.25],
            [1.0, 0.75],
        ]
    )
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)

    default_grid = VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True).generate()
    clip_grid = VoronoiTessellator(
        mesh_gen,
        cm,
        clip_to_boundary=True,
        boundary_centering="clip",
    ).generate()

    ordered_default = default_grid.sort_values("node_id").reset_index(drop=True)
    ordered_clip = clip_grid.sort_values("node_id").reset_index(drop=True)

    assert ordered_default["node_id"].tolist() == ordered_clip["node_id"].tolist()
    assert np.allclose(ordered_default["x"], ordered_clip["x"])
    assert np.allclose(ordered_default["y"], ordered_clip["y"])
    assert all(
        geom_a.equals_exact(geom_b, tolerance=1e-12)
        for geom_a, geom_b in zip(ordered_default.geometry, ordered_clip.geometry)
    )
    assert "source_x" not in default_grid.columns
    assert "boundary_centered" not in default_grid.columns


def test_boundary_inset_mirror_shifts_non_corner_boundary_centers_inward():
    cm = _build_conceptual_mesh()
    clean_polys, _, _ = cm.generate()

    nodes = np.array(
        [
            [0.0, 0.25],
            [0.0, 0.75],
            [0.5, 0.25],
            [0.5, 0.75],
            [1.0, 0.25],
            [1.0, 0.75],
        ]
    )
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)

    grid = VoronoiTessellator(
        mesh_gen,
        cm,
        clip_to_boundary=True,
        boundary_centering="inset_mirror",
    ).generate()

    assert not grid.empty
    assert {"source_x", "source_y", "boundary_centering", "boundary_inset", "boundary_centered"}.issubset(
        grid.columns
    )

    shifted_left = grid[np.isclose(grid["source_x"], 0.0)]
    shifted_right = grid[np.isclose(grid["source_x"], 1.0)]
    assert shifted_left["boundary_centered"].all()
    assert shifted_right["boundary_centered"].all()
    assert (shifted_left["x"] > shifted_left["source_x"]).all()
    assert (shifted_right["x"] < shifted_right["source_x"]).all()
    assert (grid["boundary_inset"] >= 0.0).all()


def test_boundary_inset_mirror_offsets_scale_with_local_spacing():
    cm = _build_conceptual_mesh()
    clean_polys, _, _ = cm.generate()

    nodes = np.array(
        [
            [0.0, 0.25],
            [0.0, 0.75],
            [1.0, 0.20],
            [1.0, 0.40],
            [0.5, 0.5],
        ]
    )
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)
    tessellator = VoronoiTessellator(mesh_gen, cm, boundary_centering="inset_mirror")

    prepared, _, ghosts, metadata = tessellator._prepare_boundary_centered_nodes(nodes, tags)

    coarse_inset = metadata.loc[metadata["source_x"] == 0.0, "boundary_inset"].iloc[0]
    fine_inset = metadata.loc[metadata["source_x"] == 1.0, "boundary_inset"].iloc[0]

    assert coarse_inset > fine_inset
    # Default fraction 0.25 of the nearest boundary-node spacing (0.5 and 0.2).
    assert np.isclose(coarse_inset, 0.125)
    assert np.isclose(fine_inset, 0.05)
    # One ghost per centred node on any domain: a node whose ghost is
    # dropped (lands inside, or its cell leaks) is not centred either.
    assert len(ghosts) == int(metadata["boundary_centered"].sum())
    assert not np.allclose(prepared, nodes)


def test_boundary_inset_mirror_skips_sharp_corners():
    cm = _build_conceptual_mesh()
    clean_polys, _, _ = cm.generate()

    nodes = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.5],
            [0.5, 0.5],
            [1.0, 0.5],
        ]
    )
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)
    tessellator = VoronoiTessellator(mesh_gen, cm, boundary_centering="inset_mirror")

    prepared, _, _, metadata = tessellator._prepare_boundary_centered_nodes(nodes, tags)

    corner_row = metadata[metadata["node_id"] == 1].iloc[0]
    assert not bool(corner_row["boundary_centered"])
    assert corner_row["boundary_inset"] == 0.0
    assert np.allclose(prepared[0], nodes[0])


def test_boundary_inset_mirror_keeps_node_when_ghost_lands_inside_domain():
    """Catches mirror ghosts placed back inside the domain across a narrow hole."""
    slit = [(1.0, 1.95), (3.0, 1.95), (3.0, 2.05), (1.0, 2.05)]
    domain = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], [slit])
    cm = ConceptualMesh()
    cm.add_polygon(domain, zone_id=1, densify=False)
    clean_polys, _, _ = cm.generate()

    # Two nodes on the slit's lower face are 1.0 apart, so their inset (0.25)
    # and mirror ghost reach across the 0.1-wide slit into the domain.
    slit_nodes = [[1.5, 1.95], [2.5, 1.95]]
    outer_nodes = [[2.0, 0.0], [0.0, 2.0], [4.0, 2.0], [2.0, 4.0]]
    interior_nodes = [[1.0, 1.0], [3.0, 1.0], [1.0, 3.0], [3.0, 3.0]]
    nodes = np.array(slit_nodes + outer_nodes + interior_nodes, dtype=float)
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)
    tessellator = VoronoiTessellator(mesh_gen, cm, boundary_centering="inset_mirror")

    prepared, _, ghosts, metadata = tessellator._prepare_boundary_centered_nodes(nodes, tags)

    assert not metadata.loc[:1, "boundary_centered"].any()
    assert (metadata.loc[:1, "boundary_inset"] == 0.0).all()
    assert np.array_equal(prepared[:2], nodes[:2])
    assert metadata.loc[2:5, "boundary_centered"].all()
    assert len(ghosts) == int(metadata["boundary_centered"].sum())
    assert not shapely.contains_xy(domain, ghosts[:, 0], ghosts[:, 1]).any()

    grid = tessellator.generate()
    assert grid["node_id"].is_unique
    assert grid.geometry.area.sum() == pytest.approx(domain.area)


def _unshared_interior_edges(grid, domain):
    """Return cell edges used by one cell only that do not lie on the domain boundary (MF6 disconnected faces)."""
    counts = {}
    for geom in grid.geometry:
        coords = np.round(np.asarray(geom.exterior.coords), 9)
        for a, b in zip(map(tuple, coords[:-1]), map(tuple, coords[1:])):
            key = (min(a, b), max(a, b))
            counts[key] = counts.get(key, 0) + 1
    boundary = domain.boundary.buffer(1e-9)
    return [edge for edge, count in counts.items() if count == 1 and not boundary.covers(LineString(edge))]


def test_boundary_inset_mirror_covers_domain_around_irregular_hole():
    """Catches ghost cells that reach into the domain at the reflex vertices of an irregular hole (issue #71)."""
    hole = [(3, 3), (7, 3.5), (6, 5), (7.5, 7), (4, 6.5), (4.5, 5)]
    domain = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [hole])
    cm = ConceptualMesh()
    cm.add_polygon(domain, zone_id=1, densify=False)
    clean_polys, _, _ = cm.generate()

    # Every hole vertex is reflex seen from the domain; there a mirror
    # ghost's face cuts into the domain. Hole nodes alternate short and
    # long gaps, so neighbouring insets differ and those strips are wide.
    ring = domain.interiors[0]
    distances = np.cumsum(np.r_[0.0, np.tile([0.25, 0.25, 1.2, 0.6], 20)])
    hole_nodes = [ring.interpolate(d).coords[0] for d in distances[distances < ring.length]]
    outer_nodes = [domain.exterior.interpolate(d).coords[0] for d in np.arange(0.0, 40.0, 1.0)]
    lattice = np.mgrid[0.5:10:1.0, 0.5:10:1.0].reshape(2, -1).T
    inner = domain.buffer(-0.3)
    interior_nodes = lattice[shapely.contains_xy(inner, lattice[:, 0], lattice[:, 1])]
    nodes = np.vstack([hole_nodes, outer_nodes, interior_nodes])
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)

    grid = VoronoiTessellator(mesh_gen, cm, boundary_centering="inset_mirror").generate()

    covered = unary_union(list(grid.geometry))
    assert domain.difference(covered).area < 1e-9
    assert grid.geometry.area.sum() == pytest.approx(domain.area, rel=1e-12)
    assert _unshared_interior_edges(grid, domain) == []
    # Nodes whose ghost leaked go back on the boundary and are clipped; the
    # rest keep their mirror ghost.
    hole_rows = grid["source_x"].round(9).isin(np.round(np.asarray(hole_nodes)[:, 0], 9))
    hole_modes = grid.loc[hole_rows, "boundary_centering"]
    assert (hole_modes == "clip").any()
    assert (hole_modes == "inset_mirror").mean() > 0.5
    # Detached parts of a clipped cell get fresh node_ids and their own centroid.
    clipped = grid[(grid["boundary_centering"] == "clip") & grid["node_id"].isin(tags)]
    assert not clipped["boundary_centered"].any()
    assert np.allclose(clipped[["x", "y"]].to_numpy(), clipped[["source_x", "source_y"]].to_numpy())


def test_boundary_inset_mirror_clips_every_node_on_a_circular_hole():
    """Catches ghost cells leaking at a circular hole, whose vertices are all reflex (issue #71)."""
    angles = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
    hole_nodes = np.c_[5 + 2.5 * np.cos(angles), 5 + 2.5 * np.sin(angles)]
    domain = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [hole_nodes])
    cm = ConceptualMesh()
    cm.add_polygon(domain, zone_id=1, densify=False)
    clean_polys, _, _ = cm.generate()

    outer_nodes = [domain.exterior.interpolate(d).coords[0] for d in np.arange(0.0, 40.0, 0.5)]
    lattice = np.mgrid[0.25:10:0.5, 0.25:10:0.5].reshape(2, -1).T
    inner = domain.buffer(-0.3)
    interior_nodes = lattice[shapely.contains_xy(inner, lattice[:, 0], lattice[:, 1])]
    nodes = np.vstack([hole_nodes, outer_nodes, interior_nodes])
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)

    grid = VoronoiTessellator(mesh_gen, cm, boundary_centering="inset_mirror").generate()

    covered = unary_union(list(grid.geometry))
    assert domain.difference(covered).area < 1e-9
    assert grid.geometry.area.sum() == pytest.approx(domain.area, rel=1e-12)
    assert _unshared_interior_edges(grid, domain) == []
    on_hole = np.isclose(np.hypot(grid["source_x"] - 5, grid["source_y"] - 5), 2.5)
    assert on_hole.sum() == len(hole_nodes)
    assert (grid.loc[on_hole, "boundary_centering"] == "clip").all()
    # The straight outer edges keep their mirror ghosts (corners excepted).
    on_outer = ~on_hole & grid["source_x"].notna() & (grid["boundary_inset"] > 0)
    assert on_outer.sum() == len(outer_nodes) - 4
    assert (grid.loc[on_outer, "boundary_centering"] == "inset_mirror").all()


def _staggered_lattice_nodes():
    """Unit-box lattice with boundary nodes on the edges and staggered interior rows."""
    nodes = []
    for x in (0.25, 0.5, 0.75):
        nodes.append([x, 0.0])
        nodes.append([x, 1.0])
    for y in (0.25, 0.5, 0.75):
        nodes.append([0.0, y])
        nodes.append([1.0, y])
    for x in (0.375, 0.625):
        nodes.append([x, 0.25])
        nodes.append([x, 0.75])
    for x in (0.25, 0.5, 0.75):
        nodes.append([x, 0.5])
    return np.array(nodes, dtype=float)


def test_boundary_connectivity_report_restricts_to_boundary_cells():
    cm = _build_conceptual_mesh()
    clean_polys, _, _ = cm.generate()
    domain_geom = unary_union(clean_polys.geometry)

    coords = [0.125, 0.375, 0.625, 0.875]
    nodes = np.array([[x, y] for x in coords for y in coords])
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)

    grid = VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True).generate()
    full = build_connectivity(grid, center="centroid")
    report = boundary_connectivity_report(grid, domain_geom, center="centroid")

    assert not report.empty
    assert len(report) < len(full)

    boundary = domain_geom.boundary
    cell_geoms = grid.geometry.reset_index(drop=True)
    boundary_cells = {
        i for i, geom in enumerate(cell_geoms) if geom.distance(boundary) <= 1e-8
    }
    assert (
        report["cell_id_1"].isin(boundary_cells) | report["cell_id_2"].isin(boundary_cells)
    ).all()

    interior_pairs = full[
        ~full["cell_id_1"].isin(boundary_cells) & ~full["cell_id_2"].isin(boundary_cells)
    ]
    assert not interior_pairs.empty
    merged = report.merge(
        interior_pairs[["cell_id_1", "cell_id_2"]],
        on=["cell_id_1", "cell_id_2"],
        how="inner",
    )
    assert merged.empty


def test_inset_mirror_improves_boundary_cell_centroid_orthogonality():
    cm = _build_conceptual_mesh()
    clean_polys, _, _ = cm.generate()
    domain_geom = unary_union(clean_polys.geometry)

    nodes = _staggered_lattice_nodes()
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)

    clip_grid = VoronoiTessellator(
        mesh_gen, cm, clip_to_boundary=True, boundary_centering="clip"
    ).generate()
    mirror_grid = VoronoiTessellator(
        mesh_gen, cm, clip_to_boundary=True, boundary_centering="inset_mirror"
    ).generate()

    clip_report = boundary_connectivity_report(clip_grid, domain_geom, center="centroid")
    mirror_report = boundary_connectivity_report(mirror_grid, domain_geom, center="centroid")

    assert not clip_report.empty
    assert not mirror_report.empty

    clip_error = clip_report["ortho_error"].mean()
    mirror_error = mirror_report["ortho_error"].mean()
    assert clip_error > 1.0  # the staggered clip-mode grid is measurably non-orthogonal
    assert mirror_error < clip_error


def test_boundary_centering_rejects_invalid_mode():
    cm = _build_conceptual_mesh()
    clean_polys, _, _ = cm.generate()
    mesh_gen = DummyMeshGenerator(
        nodes=np.array([[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]]),
        tags=np.array([1, 2, 3]),
        zones_gdf=clean_polys,
    )

    with pytest.raises(ValueError, match="boundary_centering"):
        VoronoiTessellator(mesh_gen, cm, boundary_centering="mirror")


class TestExportToShapefile:
    def _tessellator_with_grid(self):
        cm = _build_conceptual_mesh()
        clean_polys, _, _ = cm.generate()
        nodes = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]])
        mesh_gen = DummyMeshGenerator(nodes=nodes, tags=[1, 2, 3, 4], zones_gdf=clean_polys)
        return VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True)

    def test_writes_readable_shapefile(self, tmp_path):
        tess = self._tessellator_with_grid()
        grid = tess.generate()
        path = tmp_path / "grid.shp"
        with pytest.warns(DeprecationWarning, match="to_file"):
            tess.export_to_shapefile(str(path))
        assert path.exists()
        back = gpd.read_file(path)
        assert len(back) == len(grid)
        assert back.geometry.is_valid.all()
        assert back.geometry.area.sum() == pytest.approx(grid.geometry.area.sum())

    def test_no_grid_writes_nothing(self, tmp_path):
        tess = self._tessellator_with_grid()  # generate() never called
        path = tmp_path / "grid.shp"
        with pytest.warns(DeprecationWarning):
            tess.export_to_shapefile(str(path))
        assert not path.exists()

    def test_to_file_writes_geopackage_layer(self, tmp_path):
        tess = self._tessellator_with_grid()
        grid = tess.generate()
        path = tmp_path / "grid.gpkg"
        tess.to_file(path, layer="cells")
        back = gpd.read_file(path, layer="cells")
        assert len(back) == len(grid)

    def test_to_file_before_generate_raises(self, tmp_path):
        with pytest.raises(RuntimeError, match="generate"):
            self._tessellator_with_grid().to_file(tmp_path / "grid.gpkg")


def _lattice_nodes(minx, miny, maxx, maxy, n):
    """Return an n x n lattice of generator nodes over a bounding box."""
    xs = np.linspace(minx, maxx, n)
    ys = np.linspace(miny, maxy, n)
    return np.array([[x, y] for x in xs for y in ys])


def test_field_only_polygon_does_not_assign_zones():
    """Catches a sizing-only (embed=False) polygon stamping its zone_id onto cells."""
    cm = ConceptualMesh()
    cm.add_polygon(Polygon([(0, 0), (4, 0), (4, 4), (0, 4)]), zone_id=1)
    cm.add_polygon(
        Polygon([(1, 1), (3, 1), (3, 3), (1, 3)]),
        zone_id=99,
        z_order=5,
        resolution=0.5,
        embed=False,
    )
    clean_polys, _, _ = cm.generate()
    assert 99 in set(clean_polys["zone_id"])

    nodes = _lattice_nodes(0.0, 0.0, 4.0, 4.0, 9)
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)
    grid = VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True).generate()

    assert set(grid["zone_id"]) == {1}
    assert grid.geometry.area.sum() == pytest.approx(16.0)


def test_field_only_polygon_does_not_extend_clip_domain():
    """Catches a field-only polygon outside the embedded domain enlarging the clip."""
    cm = _build_conceptual_mesh()
    cm.generate()
    field_only = gpd.GeoDataFrame(
        {"zone_id": [99], "z_order": [5], "embed": [False]},
        geometry=[Polygon([(1, 0), (2, 0), (2, 1), (1, 1)])],
    )
    cm.clean_polygons = gpd.GeoDataFrame(
        pd.concat([cm.clean_polygons, field_only], ignore_index=True)
    )

    nodes = _lattice_nodes(0.0, 0.0, 2.0, 1.0, 5)
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=cm.clean_polygons)
    grid = VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True).generate()

    assert grid.geometry.area.sum() == pytest.approx(1.0)
    assert set(grid["zone_id"]) == {42}


def test_missing_embed_values_are_treated_as_embedded():
    """Catches NaN embed flags dropping real zones from the zone join."""
    cm = _build_conceptual_mesh()
    cm.generate()
    cm.clean_polygons["embed"] = None

    nodes = _lattice_nodes(0.1, 0.1, 0.9, 0.9, 3)
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=cm.clean_polygons)
    grid = VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True).generate()

    assert set(grid["zone_id"]) == {42}


def test_multipart_clip_keeps_node_ids_unique():
    """Catches clip-then-explode duplicating node_id when a cell reaches across a notch."""
    cm = ConceptualMesh()
    u_shape = Polygon([(0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3)])
    cm.add_polygon(u_shape, zone_id=7)
    clean_polys, _, _ = cm.generate()
    # Node 3 sits in the left prong but its raw cell also covers most of the
    # empty right prong, so clipping yields a larger detached part.
    nodes = np.array([[1.2, 0.6], [0.3, 1.7], [0.9, 2.0], [0.6, 2.8], [1.1, 0.3]])
    tags = np.arange(1, len(nodes) + 1)
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=tags, zones_gdf=clean_polys)

    grid = VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True).generate()

    assert grid["node_id"].is_unique
    assert (grid.geom_type == "Polygon").all()
    assert grid.geometry.area.sum() == pytest.approx(u_shape.area)
    fresh_ids = sorted(set(grid["node_id"]) - set(tags))
    assert len(fresh_ids) >= 1
    assert fresh_ids == list(range(6, 6 + len(fresh_ids)))
    generator_cell = grid[grid["node_id"] == 3].iloc[0]
    assert generator_cell.geometry.covers(Point(0.9, 2.0))
    assert (generator_cell["x"], generator_cell["y"]) == (0.9, 2.0)
    detached = grid[grid.geometry.covers(Point(2.5, 2.3))].iloc[0]
    assert detached["node_id"] in fresh_ids
    assert detached.geometry.area > generator_cell.geometry.area
    assert detached["x"] == pytest.approx(detached.geometry.centroid.x)
    assert detached["y"] == pytest.approx(detached.geometry.centroid.y)
    assert detached["zone_id"] == 7


def test_generators_just_outside_a_slanted_edge_still_get_a_zone():
    # Mesh nodes on a slanted domain edge can sit a floating-point hair
    # outside the zone polygon, so an intersects join alone misses them.
    domain = Polygon([(0, 0), (1, 0), (1.2, 1), (0, 1)])
    cm = ConceptualMesh()
    cm.add_polygon(domain, zone_id=7)
    cm.generate()

    edge = LineString([(1, 0), (1.2, 1)])
    outward = np.array([1.0, -0.2]) / np.hypot(1.0, 0.2)
    on_edge = [np.array(edge.interpolate(f, normalized=True).coords[0]) + 1e-12 * outward
               for f in (0.25, 0.5, 0.75)]
    interior = [(0.2, 0.2), (0.5, 0.5), (0.2, 0.8), (0.6, 0.2), (0.6, 0.8)]
    nodes = np.vstack([np.array(interior), np.array(on_edge)])
    assert not any(domain.intersects(Point(p)) for p in on_edge)

    mesher = DummyMeshGenerator(nodes, np.arange(1, len(nodes) + 1), cm.clean_polygons)
    grid = VoronoiTessellator(mesher, cm, clip_to_boundary=True).generate()

    assert grid["zone_id"].notna().all()
    assert set(grid["zone_id"]) == {7}


@pytest.mark.slow
def test_real_mesh_on_slanted_domain_assigns_every_cell_a_zone():
    from vorflow.engine import MeshGenerator

    cm = ConceptualMesh()
    cm.add_polygon(Polygon([(0, 0), (120, 0), (130, 60), (60, 90), (0, 70)]), zone_id="dom", resolution=6)
    clean = cm.generate()
    mesher = MeshGenerator(background_lc=6, verbosity=0)
    assert mesher.generate(*clean)
    grid = VoronoiTessellator(mesher, cm).generate()
    assert grid["zone_id"].eq("dom").all()


@pytest.mark.slow
def test_straight_zone_edge_with_a_size_jump_keeps_its_z_order_zone():
    # A resolution-5 zone against a resolution-20 background, edge at x = 150, no barriers: every cell
    # centred on the edge keeps the inner zone, as on develop (8987f7d gave 10 of 59 to the outer zone).
    from vorflow.engine import MeshGenerator

    cm = ConceptualMesh()
    cm.add_polygon(Polygon([(0, 0), (300, 0), (300, 300), (0, 300)]), zone_id=1, resolution=20.0)
    cm.add_polygon(Polygon([(0, 0), (150, 0), (150, 300), (0, 300)]), zone_id=2, resolution=5.0, z_order=1)
    mesher = MeshGenerator(background_lc=20.0, verbosity=0)
    assert mesher.generate(*cm.generate())
    grid = VoronoiTessellator(mesher, cm).generate()
    on_edge = np.isclose(grid["x"], 150.0, atol=1e-6) & (grid["y"] > 1) & (grid["y"] < 299)
    assert on_edge.sum() > 50
    assert (grid.loc[on_edge, "zone_id"] == 2).all()


@pytest.mark.parametrize("next_to_a_barrier", [False, True])
def test_cell_spanning_a_zone_edge_next_to_a_barrier_takes_the_zone_holding_most_of_it(next_to_a_barrier):
    # Node 2 sits on the corner of the inner zone, so its cell is about a quarter inside it. Away from barriers
    # the z_order rule gives it the inner zone, as before. When it touches a barrier site's cell (node 4) it
    # goes to the outer zone, which holds most of it. Node 3, on a straight stretch of the edge, splits evenly
    # and keeps the z_order zone either way.
    cm = ConceptualMesh()
    cm.add_polygon(Polygon([(0, 0), (4, 0), (4, 4), (0, 4)]), zone_id="outer")
    cm.add_polygon(Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]), zone_id="inner", z_order=1)
    clean_polys, _, _ = cm.generate()
    nodes = np.array([[1.0, 1.0], [2.0, 2.0], [2.0, 1.0], [3.0, 3.0], [3.0, 1.0], [1.0, 3.0]])
    mesh_gen = DummyMeshGenerator(nodes=nodes, tags=np.arange(1, len(nodes) + 1), zones_gdf=clean_polys)
    mesh_gen.node_is_site = np.arange(1, len(nodes) + 1) == 4 if next_to_a_barrier else None

    grid = VoronoiTessellator(mesh_gen, cm, clip_to_boundary=True).generate().set_index("node_id")

    assert grid.loc[1, "zone_id"] == "inner"
    assert grid.loc[2, "zone_id"] == ("outer" if next_to_a_barrier else "inner")
    assert grid.loc[3, "zone_id"] == "inner"


def test_zone_share_sums_every_polygon_row_of_a_zone():
    # Zone 2 is three tiles meeting zone 3 at (150, 150). The cell centred there is 62.5% zone 2 (25% + 25% +
    # 12.5%) and 37.5% zone 3, more than any one tile: it keeps zone 2.
    zones = gpd.GeoDataFrame({"zone_id": [2, 2, 2, 3], "z_order": [2, 2, 2, 1]}, geometry=[
        Polygon([(150, 150), (100, 150), (100, 200), (150, 200)]),
        Polygon([(150, 150), (150, 100), (100, 100), (100, 150)]),
        Polygon([(150, 150), (200, 100), (150, 100)]),
        Polygon([(150, 150), (150, 200), (200, 200), (200, 100)]),
    ])
    grid = gpd.GeoDataFrame({"node_id": [1], "x": [150.0], "y": [150.0], "zone_id": [2], "z_order": [2]},
                            geometry=[shapely.box(140, 140, 160, 160)])

    out = tessellator_module._edge_cells_to_majority_zone(grid, zones, band=np.array([True]))

    assert out["zone_id"].tolist() == [2]
