"""A fill ring that crosses the band's skin is refused before meshing, on every path.

On the seam-conforming path at np 3 (an annulus, the band's top at 60 degrees) one rank's
fill ring held a straight connector, 5.4 cells long, from a wall vertex across the
band's tip: the seam skirted the tip without crossing it, its vertices were carved, and
the connector closing the span cut through the band. The check before meshing tested the
ring only against itself, and gmsh spun on that ring while the other ranks waited.

What is asserted: that rank's ring and skin (the dumped coordinates below) are refused,
two crossings and the band's tip outside the ring; a hole inside its ring, one touching it at a vertex, and one touching it
along an edge pass; a hole outside is refused; and the seam-conforming loop builder
refuses a connector that would cut the band, naming seams='gather', while a span whose
connector clears the band is closed as before.

A ring that touches itself is refused too. Two outcrop placements with a rail point
projected onto the wall (an experiment, not on this branch) built cavity rings in
which a vertex lies on a non-adjacent edge of the same ring, at 1e-15 of the edge: not
a proper crossing, so the crossing count is 0, and gmsh spun on both. What is asserted:
both dumped rings are refused, naming the vertex and the edge; the first ring with
that vertex moved 1e-6 and 1e-2 of the edge to the inside passes, and moved 1e-12 (within
the guard's 1e-9) is refused; and the closest ring of a placement that completes
(1.8e-2) passes.

Both guards are reached through the placement: each, made to raise, makes
place_fault_ribbon_2d refuse with its reason. And the on-edge band of the inside test is
relative to the ring's size: at a ring 1e-6 across, a hole vertex 1e-15 inside an edge
is inside, and one on the edge is still not; and the connector's touch test is
relative too, so a segment 1e-9 of its length beside a band edge is not touching it at
any scale.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities import place_surface

from underworld3.utilities.place_surface import (_conform_fill_loops_2d,
                                                 _inside_polygon,
                                                 _loop_self_crossings,
                                                 _refuse_a_ring_crossing_the_band,
                                                 _refuse_a_ring_touching_itself,
                                                 _ring_crossings_with_holes,
                                                 _ring_self_touch,
                                                 _segments_cross)

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

# rank 1's fill ring and the band's skin from the hang (H1, campaigns 35e32c5)
RING = np.array([
    [0.4562106545337385, 0.8898718102569032],
    [0.4320053900932673, 0.75733803892744],
    [0.4349266804031123, 0.7340500016818594],
    [0.436626525405941, 0.7093697301826025],
    [0.4588536166950215, 0.6984799768908412],
    [0.4605942193191871, 0.67388844661195],
    [0.4828620682296044, 0.6630874345405543],
    [0.4842696292189068, 0.6386553232886965],
    [0.5065004206350616, 0.6277618903355993],
    [0.5081668834720612, 0.6029731336162858],
    [0.530656576735913, 0.5917230551957329],
    [0.5524881362335016, 0.5809008948400005],
    [0.5729537052260599, 0.5945786328864668],
    [0.5938406619307506, 0.6082201654350287],
    [0.6142083292373586, 0.6216758384208991],
    [0.637206115477099, 0.6356419964019787],
    [0.630195980093634, 0.6543308851175753],
    [0.6283293035704807, 0.6748365758210064],
    [0.6085896962879392, 0.6870012586672686],
    [0.6109896282144478, 0.7091342597424272],
    [0.5904273696468085, 0.7218558613208136],
    [0.5954666405930005, 0.7468654241854769],
    [0.5775437210450446, 0.762463587553368],
    [0.5565211948966339, 0.7739479415361539],
    [0.5596211694063532, 0.7986851513975703],
    [0.5390224651320603, 0.8127291100937066],
    [0.5425462615158974, 0.8400259246684733],
    [0.5214352009266559, 0.8532908831310565],
    [0.4999999974436951, 0.866025405260322],
    [0.47825397593390945, 0.8782215748337134],
])
SKIN = np.array([
    [0.4720993649053892, 0.7560975458586893],
    [0.45959936490538916, 0.7777481809533002],
    [0.44709936490538915, 0.7993988160479111],
    [0.43459936490538914, 0.8210494511425221],
    [0.42209936490538913, 0.842700086237133],
    [0.4437500000000001, 0.8552000862371331],
    [0.46540063509461105, 0.8677000862371331],
    [0.47790063509461106, 0.8460494511425221],
    [0.49040063509461107, 0.8243988160479112],
    [0.502900635094611, 0.8027481809533001],
    [0.5154006350946111, 0.7810975458586892],
    [0.527900635094611, 0.7594469107640782],
    [0.5404006350946111, 0.7377962756694674],
    [0.5529006350946111, 0.7161456405748563],
    [0.5654006350946111, 0.6944950054802452],
    [0.5779006350946112, 0.6728443703856342],
    [0.5904006350946113, 0.6511937352910231],
    [0.5687500000000003, 0.6386937352910231],
    [0.5470993649053894, 0.6261937352910232],
    [0.5345993649053893, 0.6478443703856342],
    [0.5220993649053892, 0.6694950054802453],
    [0.5095993649053892, 0.6911456405748564],
    [0.4970993649053892, 0.7127962756694672],
    [0.48459936490538913, 0.7344469107640783],
])



def _numbered(ring_pts, *holes):
    Xall = np.vstack([ring_pts, *holes])
    ring = list(range(len(ring_pts)))
    out, start = [], len(ring_pts)
    for h in holes:
        out.append(list(range(start, start + len(h))))
        start += len(h)
    return Xall, ring, out


def test_the_hung_ranks_ring_is_refused():
    Xall, ring, holes = _numbered(RING, SKIN)
    # the chord cuts across the band's tip: two crossings, and the tip's vertices
    # lie outside the ring, so the hole is counted outside as well
    assert _ring_crossings_with_holes(Xall, ring, holes) == (2, 1)
    with pytest.raises(ValueError, match="crosses the band's skin 2 time"):
        _refuse_a_ring_crossing_the_band(Xall, ring, holes)


SQUARE = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])


@pytest.mark.parametrize("hole", [
    [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]],          # inside
    [[0.0, 0.0], [1.0, 0.5], [0.5, 1.0]],                      # touching at a vertex
    [[1.0, 0.0], [2.0, 0.0], [1.5, 1.0]],                      # touching along an edge
], ids=["inside", "vertex", "edge"])
def test_a_hole_inside_or_touching_the_ring_passes(hole):
    Xall, ring, holes = _numbered(SQUARE, np.array(hole))
    assert _ring_crossings_with_holes(Xall, ring, holes) == (0, 0)
    _refuse_a_ring_crossing_the_band(Xall, ring, holes)


def test_a_hole_outside_the_ring_is_refused():
    Xall, ring, holes = _numbered(SQUARE, np.array([[5.0, 5.0], [6.0, 5.0], [5.5, 6.0]]))
    with pytest.raises(ValueError, match="1 hole"):
        _refuse_a_ring_crossing_the_band(Xall, ring, holes)


# A ring whose stretch 2 -> 3 -> 4 -> 5 is seam, with 3 and 4 carved: the span's
# surviving ends are 2 and 5, and it is closed by the straight edge y = 2.
RING_X = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [3.0, 4.0], [1.0, 4.0], [0.0, 2.0]])
SEAM = {(2, 3), (3, 4), (4, 5)}
VICTIM = np.array([False, False, False, True, True, False])


def _loops(band):
    return _conform_fill_loops_2d([[0, 1, 2, 3, 4, 5]], RING_X, VICTIM, SEAM,
                                  np.asarray(band, dtype=float), [[0, 1, 2, 3]], [], 6)


def test_a_connector_that_would_cut_the_band_is_refused():
    # a band tip below the seam path but across y = 2: the seam edges miss it
    tip = [[2.0, 1.5], [2.3, 2.5], [2.0, 3.0], [1.7, 2.5]]
    with pytest.raises(RuntimeError, match="seams='gather'"):
        _loops(tip)


def test_a_connector_clear_of_the_band_closes_the_span():
    clear = [[2.0, 0.5], [2.3, 1.0], [2.0, 1.5], [1.7, 1.0]]
    loops = _loops(clear)
    assert loops and len(loops[0][0]) == 4          # 0, 1, 2, 5: the span closed


# the touching rings (116 experiment, campaigns issue-sweep/probes/gmsh-spin) and the
# closest ring of a placement that completes (dip 20, k 0.95, the same build)
_RING_DIP15 = np.array([
    [-0.1243437088860771, 0.9922392060690076], [-0.13419919466002833, 0.9749659520020152],
    [-0.11995506973292487, 0.9541732437462267], [-0.09585545903187015, 0.9506537895574305],
    [-0.07308629694481276, 0.93713957181159], [-0.04924414041235953, 0.9444128000064199],
    [-0.027106455441841277, 0.938133329820901], [-0.0051124576898938755, 0.9272869537036792],
    [0.012055114874028128, 0.910899497794213], [0.03043936910191683, 0.9198663937571202],
    [0.053246934963723576, 0.9150313145966408], [0.07605450082553032, 0.9101962354361613],
    [0.09921303801827827, 0.8963100050499093], [0.11968693777112996, 0.9023574251859714],
    [0.14014455408166196, 0.8949829333968933], [0.16262031273580907, 0.885074608085626],
    [0.1875676759113084, 0.8769239517024146], [0.2078122593032964, 0.8912407793637062],
    [0.22460293454567848, 0.9062876777995433], [0.2413936097880606, 0.9213345762353805],
    [0.231957269935515, 0.9481312446506349], [0.2225209300829694, 0.9749279130658893],
    [0.19814613924660193, 0.9801724886476189], [0.1736481736365504, 0.9848077537228728],
    [0.14904226206906632, 0.9888308268441757], [0.124343700465749, 0.9922392071242117],
    [0.10307648993591371, 0.994635446166131], [0.12772549375173967, 0.9917725225564116],
    [0.15135935007092335, 0.9815752888918485], [0.1755074957281501, 0.9751048127642855],
    [0.19965564138537686, 0.9686343366367225], [0.19318516525781385, 0.9444861909794958],
    [0.18671468913025083, 0.9203380453222691], [0.16256654347302407, 0.9268085214498322],
    [0.13841839781579732, 0.9332789975773952], [0.11427025215857058, 0.9397494737049582],
    [0.09012210650134388, 0.9462199498325212], [0.07115311076003644, 0.951101032342622],
    [0.05218411501872901, 0.9559821148527228], [0.03321511927742158, 0.9608631973628236],
    [0.014246123536114139, 0.9657442798729243], [-0.004722872205193276, 0.9706253623830251],
    [-0.023691867946500716, 0.9755064448931259], [-0.042660863687808144, 0.9803875274032267],
    [-0.0616298594291156, 0.9852686099133274], [-0.08059885517042305, 0.9901496924234282],
    [-0.09956785091173063, 0.9950307749335291],
])
_RING_DIP10 = np.array([
    [-0.19814614716209503, 0.9801724870474674], [-0.2043313481850557, 0.9559647707476244],
    [-0.1861417585552476, 0.9370016301941139], [-0.1650982194946136, 0.9473471640645683],
    [-0.1409366293962927, 0.9372331116433934], [-0.11683701869523798, 0.9337136574545972],
    [-0.09385477326863156, 0.9232644524020261], [-0.07108561118157418, 0.9097502346561857],
    [-0.05031713485775537, 0.9236253540657495], [-0.02832313710580797, 0.9127789779485276],
    [-0.006329139353860574, 0.9019326018313057], [0.012055114874028128, 0.910899497794213],
    [0.03387847732197884, 0.8992053377729211], [0.05668604318378558, 0.8943702586124417],
    [0.07923115902855897, 0.8841369054066848], [0.09921303801827827, 0.8963100050499093],
    [0.1223715752110262, 0.8824237746636574], [0.14014455408166196, 0.8949829333968933],
    [0.16262031273580907, 0.885074608085626], [0.1875676759113084, 0.8769239517024146],
    [0.2078122593032964, 0.8912407793637062], [0.22460293454567848, 0.9062876777995433],
    [0.2413936097880606, 0.9213345762353805], [0.231957269935515, 0.9481312446506349],
    [0.2225209300829694, 0.9749279130658893], [0.19814613924660193, 0.9801724886476189],
    [0.1736481736365504, 0.9848077537228728], [0.14904226206906632, 0.9888308268441757],
    [0.124343700465749, 0.9922392071242117], [0.0995678422928587, 0.9950307757959774],
    [0.07473008916437321, 0.997203797512567], [0.04984588116184589, 0.9987569214434507],
    [0.028980431054779675, 0.9995376514080088], [0.05382008178960378, 0.9985088755301359],
    [0.07820178591758896, 0.9903465805002855], [0.1028219797428941, 0.9860053760586122],
    [0.1274421735681993, 0.981664171616939], [0.15206236739350457, 0.9773229671752657],
    [0.17668256121880976, 0.9729817627335924], [0.20130275504411496, 0.9686405582919191],
    [0.19696155060244167, 0.9440203644666139], [0.19262034616076837, 0.9194001706413086],
    [0.16800015233546317, 0.9237413750829819], [0.14337995851015797, 0.9280825795246552],
    [0.11875976468485282, 0.9324237839663285], [0.09413957085954762, 0.9367649884080017],
    [0.06951937703424237, 0.941106192849675], [0.044899183208937224, 0.9454473972913483],
    [0.02027898938363202, 0.9497886017330215], [0.0008862722720534887, 0.9532905167892594],
    [-0.018506444839525044, 0.9567924318454971], [-0.03789916195110358, 0.960294346901735],
    [-0.057291879062682106, 0.9637962619579727], [-0.07668459617426063, 0.9672981770142106],
    [-0.09607731328583918, 0.9708000920704484], [-0.1154700303974177, 0.9743020071266862],
    [-0.13486274750899624, 0.977803922182924], [-0.15425546462057468, 0.9813058372391618],
    [-0.173648181732153, 0.9848077522953996],
])
_RING_PASSING = np.array([
    [-0.14904227032910533, 0.9888308255991749], [-0.1588514310830663, 0.9712502251152112],
    [-0.1440546804339796, 0.9576926979350228], [-0.11995506973292487, 0.9541732437462267],
    [-0.09585545903187015, 0.9506537895574305], [-0.07308629694481276, 0.93713957181159],
    [-0.05031713485775537, 0.9236253540657495], [-0.02832313710580797, 0.9127789779485276],
    [-0.006329139353860574, 0.9019326018313057], [0.012055114874028128, 0.910899497794213],
    [0.03387847732197884, 0.8992053377729211], [0.05668604318378558, 0.8943702586124417],
    [0.07923115902855897, 0.8841369054066848], [0.10238969622130692, 0.8702506750204329],
    [0.12473339891598045, 0.859613187998179], [0.14720915757012754, 0.8497048626869117],
    [0.16943174764641833, 0.8389052746916035], [0.18991779004722437, 0.852543513221057],
    [0.21016237343921235, 0.8668603408823488], [0.2299352926141711, 0.8806723057940558],
    [0.22460293454567848, 0.9062876777995433], [0.2413936097880606, 0.9213345762353805],
    [0.231957269935515, 0.9481312446506349], [0.2225209300829694, 0.9749279130658893],
    [0.19814613924660193, 0.9801724886476189], [0.1736481736365504, 0.9848077537228728],
    [0.14904226206906632, 0.9888308268441757], [0.124343700465749, 0.9922392071242117],
    [0.0995678422928587, 0.9950307757959774], [0.07473008916437321, 0.997203797512567],
    [0.04984588116184589, 0.9987569214434507], [0.02493068716504404, 0.9996891821148605],
    [-4.574857317995946e-09, 1.0], [0.008550503583141753, 0.9997423155196477],
    [0.03204281910278951, 0.991191811936506], [0.055535134622437234, 0.9826413083533642],
    [0.07902745014208488, 0.9740908047702225], [0.1025197656617326, 0.9655403011870808],
    [0.12601208118138035, 0.9569897976039391], [0.1495043967010281, 0.9484392940207973],
    [0.17299671222067584, 0.9398887904376555], [0.19648902774032356, 0.9313382868545137],
    [0.1879385241571818, 0.907845971334866], [0.17938802057404002, 0.8843536558152183],
    [0.1558957050543923, 0.8929041593983601], [0.13240338953474456, 0.9014546629815019],
    [0.10891107401509686, 0.9100051665646437], [0.08541875849544922, 0.9185556701477854],
    [0.06192644297580151, 0.9271061737309271], [0.038434127456153745, 0.9356566773140688],
    [0.01494181193650603, 0.9442071808972106], [-0.008550503583141635, 0.9527576844803523],
    [-0.025092390054989533, 0.9583979018501602], [-0.041634276526837405, 0.9640381192199681],
    [-0.05817616299868534, 0.969678336589776], [-0.07471804947053329, 0.9753185539595839],
    [-0.09125993594238122, 0.9809587713293918], [-0.10780182241422916, 0.9865989886991997],
    [-0.1243437088860771, 0.9922392060690076],
])


def _all(P):
    return np.arange(len(P))


@pytest.mark.parametrize("ring, vertex, edge", [(_RING_DIP15, 27, 24), (_RING_DIP10, 33, 30)],
                         ids=["dip15", "dip10"])
def test_a_ring_touching_itself_is_refused(ring, vertex, edge):
    assert _loop_self_crossings(ring) == 0
    rel, i, j = _ring_self_touch(ring)
    assert (i, j) == (vertex, edge) and rel < 1e-12
    x, y = ring[vertex]
    with pytest.raises(ValueError, match=rf"touches itself: its vertex at \({x:.6g}, {y:.6g}\)"):
        _refuse_a_ring_touching_itself(ring, _all(ring))


def _moved_inside(rel):
    P = _RING_DIP15.copy()
    e = P[25] - P[24]
    P[27] = P[27] + rel * np.array([-e[1], e[0]])
    return P


@pytest.mark.parametrize("rel", [1e-6, 1e-2])
def test_the_vertex_moved_inside_passes(rel):
    P = _moved_inside(rel)
    assert _loop_self_crossings(P) == 0
    _refuse_a_ring_touching_itself(P, _all(P))


def test_a_vertex_within_the_tolerance_is_refused():
    # gmsh meshes the ring at 1e-12 inside, but only with a cell 1e-12 of the edge
    # across: the guard's 1e-9 refuses it on purpose
    P = _moved_inside(1e-12)
    with pytest.raises(ValueError, match="touches itself"):
        _refuse_a_ring_touching_itself(P, _all(P))


def test_the_closest_completing_ring_passes():
    rel, _, _ = _ring_self_touch(_RING_PASSING)
    assert 1e-2 < rel < 3e-2
    _refuse_a_ring_touching_itself(_RING_PASSING, _all(_RING_PASSING))


@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_the_inside_test_is_relative_to_the_rings_size(scale):
    ring = scale * np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    hole = scale * np.array([[0.4, 0.0], [0.6, 0.3], [0.4, 0.3]])
    hole[0, 1] += 1e-9 * scale                     # 1e-15 inside the edge at scale 1e-6
    X = np.vstack([ring, hole])
    assert _ring_crossings_with_holes(X, [0, 1, 2, 3], [[4, 5, 6]]) == (0, 0)
    assert _inside_polygon(ring, hole[0])
    assert not _inside_polygon(ring, scale * np.array([0.4, 0.0]))


@pytest.mark.skipif(uw.mpi.size > 1, reason="serial: the spy raises on one rank")
@pytest.mark.parametrize("guard", ["_refuse_a_ring_touching_itself",
                                   "_refuse_a_ring_crossing_the_band"])
def test_the_placement_refuses_through_each_guard(guard, monkeypatch):
    h = 0.05
    box = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(1, 1),
                                            cellSize=h, regular=True)
    trace = np.array([0.3, 0.6]) + (h * np.arange(7))[:, None] * np.array([0.8, -0.6])

    def refuse(*args, **kwargs):
        raise ValueError(f"spy {guard}")

    monkeypatch.setattr(place_surface, guard, refuse)
    with pytest.raises(Exception, match=f"spy {guard}"):
        place_surface.place_fault_ribbon_2d(box, [("Fault", trace)], 2 * h, margin_rings=2,
                                            clearance=0.3, split=True, mesher="ladder")


@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_the_connectors_touch_test_is_relative(scale):
    A, B = scale * np.array([0.0, 0.0]), scale * np.array([1.0, 0.0])
    # parallel, 1e-9 of its length away (1e-15 at scale 1e-6), over the edge's
    # span: not touching
    P, Q = scale * np.array([0.2, 1e-9]), scale * np.array([0.8, 1e-9])
    assert not _segments_cross(P, Q, A, B)
    # one end on the edge: touching
    assert _segments_cross(scale * np.array([0.5, 0.0]), scale * np.array([0.5, 1.0]), A, B)
