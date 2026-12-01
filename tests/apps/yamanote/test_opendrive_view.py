# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Set ODRCORE_PROTOTYPE to the checkout that contains odrcore."""

from dataclasses import fields
import importlib
from io import BytesIO
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from solvcon.apps.yamanote import opendrive


@pytest.fixture(scope='module')
def prototype():
    checkout = os.environ.get('ODRCORE_PROTOTYPE')
    if not checkout:
        pytest.skip('set ODRCORE_PROTOTYPE to compare Lanelet2 views')
    package = Path(checkout).resolve() / 'odrcore'
    assert (package / 'view.py').is_file(), package
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(package.parent))
        module = importlib.import_module('odrcore')
        assert Path(module.__file__).resolve().parent == package
        yield module


def section_from_records(proto, src, road, end, lane_offset, members):
    model = proto.model
    sec = model.LaneSection(src.s0, road)
    road.sections.append(sec)

    def boundary(record, offset):
        marks = [model.MarkSegment(**vars(m)) for m in record.marks]
        marks.sort(key=lambda m: m.s_offset)
        edge = model.Boundary(record.id, sec, offset, marks)
        members[id(record)] = edge
        return edge

    sec.center = boundary(src.center, lane_offset.restrict(src.s0, end))
    polynomial = proto.geom.PiecewisePoly3
    for lane_id in sorted(src.lane_records, key=abs):
        lane = src.lane_records[lane_id]
        if lane_id == 0:
            assert lane.inner is lane.outer is src.center
            continue
        inner = members[id(lane.inner)]
        if lane.border.segs:
            offset = polynomial(lane.border.segs).shifted(src.s0)
        else:
            width = polynomial(lane.width.segs).shifted(src.s0)
            offset = inner.t + width if lane_id > 0 else inner.t - width
        outer = boundary(lane.outer, offset)
        record = model.Lane(
            sec, lane.odr_id, inner, outer, type=lane.type, level=lane.level,
            direction=lane.direction, link=model.LaneLink(**vars(lane.link)),
            speed=[model.SpeedLimit(**vars(s)) for s in lane.speed],
            access=[model.AccessRule(**vars(a)) for a in lane.access])
        side = sec.left if lane_id > 0 else sec.right
        side.append(record)
        members[id(lane)] = record


def rebuild(proto, source):
    """Build the prototype model from RoadMap records."""
    model = proto.model
    result = model.Map(frame=model.Frame(**vars(source.frame)))
    members = {}
    for src in source.roads.values():
        line = src.refline
        curves = []
        for segment in line.plan:
            args = vars(segment).copy()
            if (isinstance(segment, opendrive.ParamPoly3)
                    and not segment.p_range):
                args['p_range'] = 'arcLength'
            curves.append(getattr(proto.geom, type(segment).__name__)(**args))
        polynomial = proto.geom.PiecewisePoly3
        refline = proto.geom.RefLine(curves, polynomial(line.elevation.segs),
                                     polynomial(line.superelevation.segs))
        road = model.Road(src.id, src.name, src.length, refline,
                          rule=src.rule, junction=src.junction)
        result.roads[src.id] = road
        for name in ('predecessor', 'successor'):
            link = getattr(src, name)
            if link:
                setattr(road, name, model.RoadLink(**vars(link)))
        road.road_type = [model.RoadType(
            t.s, t.type, t.country, model.SpeedLimit(**vars(t.speed))
            if t.speed else None) for t in src.road_type]
        ends = [s.s0 for s in src.sections[1:]] + [road.length]
        offset = polynomial(src.lane_offset.segs)
        for section, end in zip(src.sections, ends):
            section_from_records(proto, section, road, end, offset, members)
        for signal in src.signals:
            record = model.Signal(road=road, **vars(signal))
            road.signals.append(record)
            result.signals[record.id] = record
            members[id(signal)] = record
        road.signal_refs = [model.SignalReference(road=road, **vars(ref))
                            for ref in src.signal_refs]
    for src in source.junctions.values():
        connections = [model.Connection(**vars(c)) for c in src.connections]
        result.junctions[src.id] = model.Junction(
            src.id, src.name, src.type, connections)
    result.reindex()
    if source.regulations is None:
        proto.parse._regulations(result)
    else:
        for reg in source.regulations.values():
            roles = {role: [members[id(m)] for m in objects]
                     for role, objects in reg.roles.items()}
            anchor = members[id(reg.anchor)] if reg.anchor else None
            result.regulations[reg.id] = model.Regulation(
                reg.id, reg.kind, roles, anchor, attrs=reg.attrs)
    return result


def check_views(expected, actual, spacing=2.0):
    reference = expected.lanelet2(spacing)
    rebuilt = actual.lanelet2(spacing)
    for layer in fields(reference):
        want = getattr(reference, layer.name)
        assert getattr(rebuilt, layer.name) == want, layer.name
    for ll in rebuilt.lanelets.values():
        for bound in (ll.left, ll.right):
            assert bound.line is rebuilt.lines[bound.id]
    for line in rebuilt.lines.values():
        assert all(p is rebuilt.points[p.id] for p in line.points)


@pytest.mark.parametrize('name', ['arc_spiral', 'junction',
                                  'straight_three_sections'])
def test_prototype_fixtures(prototype, name):
    path = Path(prototype.__file__).parent / 'tests' / 'fixtures'
    data = (path / (name + '.xodr')).read_bytes()
    source = opendrive.load(BytesIO(data))
    expected = prototype.loads(data)
    actual = rebuild(prototype, source)
    check_views(expected, actual)
    assert prototype.osm.dumps(actual) == prototype.osm.dumps(expected)


def test_junction_route(prototype):
    path = Path(__file__).parent / 'data' / 'opendrive_junction.xodr'
    actual = rebuild(prototype, opendrive.load(path))
    check_views(prototype.load(path), actual)
    view = actual.lanelet2()
    incoming = view.lanelet(('02', 0, -2))
    connecting = view.lanelet(('01', 0, -1))
    assert view.successors(incoming.id) == [connecting.id]
    assert connecting.regulations


def test_poly3_view(prototype):
    path = Path(__file__).parent / 'data' / 'opendrive_curve.xodr'
    root = ET.parse(path).getroot()
    elem = root.find('.//geometry')
    elem.remove(elem.find('line'))
    ET.SubElement(elem, 'poly3', a='1', b='0.2', c='0.01', d='0')
    data = ET.tostring(root)
    check_views(prototype.loads(data),
                rebuild(prototype, opendrive.load(BytesIO(data))))


def test_explicit_regulation_roles(prototype):
    path = Path(prototype.__file__).parent / 'tests/fixtures/junction.xodr'
    expected = prototype.load(path)
    source = opendrive.load(path)
    src = source.roads['1'].sections[0].lane_records[-1]
    other = source.roads['4'].sections[0].lane_records[-1]
    signal = source.roads['1'].signals[0]
    source.regulations = {'priority': opendrive.Regulation(
        'priority', 'right_of_way',
        {'refers': [src], 'yield': [other], 'ref_line': [src.outer]},
        signal, attrs={'fallback': 'yes'})}
    lane = expected.lanes['1', 0, -1]
    expected.regulations = {'priority': prototype.model.Regulation(
        'priority', 'right_of_way',
        {'refers': [lane], 'yield': [expected.lanes['4', 0, -1]],
         'ref_line': [lane.outer]}, expected.signals['tl1'],
        attrs={'fallback': 'yes'})}
    check_views(expected, rebuild(prototype, source))


def test_signal_reference_edit(prototype):
    path = Path(prototype.__file__).parent / 'tests/fixtures/junction.xodr'
    data = path.read_bytes()
    source = opendrive.load(BytesIO(data))
    source.roads['3'].signal_refs.clear()
    root = ET.fromstring(data)
    signals = root.find("road[@id='3']/signals")
    signals.remove(signals.find('signalReference'))
    expected = prototype.loads(ET.tostring(root))
    actual = rebuild(prototype, source)
    check_views(expected, actual)
    view = actual.lanelet2()
    assert view.lanelet(('1', 0, -1)).regulations
    assert not view.lanelet(('3', 0, -1)).regulations


@pytest.mark.parametrize(('name', 'spacing'), [
    ('yamanote', 2.0), ('yamanote_roads', 20.0)])
def test_yamanote(prototype, name, spacing):
    path = Path(prototype.__file__).parent / 'examples' / (name + '.xodr')
    if name == 'yamanote_roads' and not path.is_file():
        pytest.skip('generate examples/yamanote_roads.xodr in the prototype')
    actual = rebuild(prototype, opendrive.load(path))
    check_views(prototype.load(path), actual, spacing)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
