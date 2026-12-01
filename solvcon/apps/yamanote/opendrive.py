# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Read a self-contained OpenDRIVE file into road and lane records."""

from __future__ import annotations

from dataclasses import dataclass, field
import xml.etree.ElementTree as ET

__all__ = ['RoadMap', 'load']


@dataclass
class PlanGeom:
    """Use meters for position and length, and radians for heading."""

    s0: float
    length: float
    x0: float
    y0: float
    hdg0: float


@dataclass
class Line(PlanGeom):
    pass


@dataclass
class Arc(PlanGeom):
    curvature: float


@dataclass
class Spiral(PlanGeom):
    curv_start: float
    curv_end: float


@dataclass
class Poly3(PlanGeom):
    a: float
    b: float
    c: float
    d: float


@dataclass
class ParamPoly3(PlanGeom):
    a_u: float
    b_u: float
    c_u: float
    d_u: float
    a_v: float
    b_v: float
    c_v: float
    d_v: float
    p_range: str | None


@dataclass
class PiecewisePoly3:
    """Keep (start, a, b, c, d) in file order for each polynomial."""

    segs: list[tuple[float, float, float, float, float]] = field(
        default_factory=list)


@dataclass
class RefLine:
    """Measure profile starts along the road reference line in meters."""

    plan: list[PlanGeom]
    elevation: PiecewisePoly3
    superelevation: PiecewisePoly3


@dataclass
class Frame:
    geo_reference: str | None = None
    offset: tuple[float, float, float, float] | None = None


@dataclass
class Header:
    rev_major: int
    rev_minor: int
    name: str
    frame: Frame
    version: str = ''
    date: str = ''
    vendor: str = ''
    north: float | None = None
    south: float | None = None
    east: float | None = None
    west: float | None = None
    user_data: list[tuple[str, str]] = field(default_factory=list)

    @property
    def geo_reference(self):
        return self.frame.geo_reference

    @property
    def offset(self):
        return self.frame.offset


@dataclass
class MarkSegment:
    s_offset: float
    type: str = 'none'
    weight: str | None = None
    color: str | None = None
    material: str | None = None
    width: float | None = None
    lane_change: str | None = None
    height: float | None = None


@dataclass
class Boundary:
    """Share a lane edge with markings measured from the section start."""

    id: str
    marks: list[MarkSegment] = field(default_factory=list)


@dataclass
class Lane:
    odr_id: int
    type: str
    level: bool
    direction: str
    inner: Boundary
    outer: Boundary
    width: PiecewisePoly3
    border: PiecewisePoly3


@dataclass
class LaneSection:
    s0: float
    center: Boundary
    lane_records: dict[int, Lane]
    single_side: bool | None = None

    @property
    def lanes(self) -> dict[int, str]:
        """Return lane types by signed lane ID, including the center lane."""
        return {key: lane.type for key, lane in self.lane_records.items()}


@dataclass
class Road:
    id: str
    refline: RefLine
    lane_offset: PiecewisePoly3
    name: str = ''
    length: float = 0.0
    sections: list[LaneSection] = field(default_factory=list)
    rule: str = 'RHT'
    user_data: list[tuple[str, str]] = field(default_factory=list)

    @property
    def geometries(self):
        return self.refline.plan


@dataclass
class RoadMap:
    header: Header
    roads: dict[str, Road]

    @property
    def frame(self):
        return self.header.frame


def _floats(elem, *names):
    return tuple(float(elem.attrib[name]) for name in names)


def _number(elem, name, default=None):
    value = elem.get(name)
    return default if value is None else float(value)


def _geometry(elem) -> PlanGeom:
    base = _floats(elem, 's', 'length', 'x', 'y', 'hdg')
    shapes = [child for child in elem
              if child.tag not in ('userData', 'dataQuality')]
    if len(shapes) != 1:
        raise ValueError('expected one shape per <geometry>')
    shape = shapes[0]
    if shape.tag == 'line':
        return Line(*base)
    if shape.tag == 'arc':
        return Arc(*base, float(shape.attrib['curvature']))
    if shape.tag == 'spiral':
        return Spiral(*base, *_floats(shape, 'curvStart', 'curvEnd'))
    if shape.tag == 'poly3':
        return Poly3(*base, *_floats(shape, 'a', 'b', 'c', 'd'))
    if shape.tag == 'paramPoly3':
        coeffs = _floats(shape, 'aU', 'bU', 'cU', 'dU', 'aV', 'bV', 'cV',
                         'dV')
        return ParamPoly3(*base, *coeffs, shape.get('pRange'))
    raise ValueError(f'unknown plan geometry <{shape.tag}>')


def _profile(elem, path, start):
    return PiecewisePoly3([_floats(part, start, 'a', 'b', 'c', 'd')
                           for part in elem.findall(path)])


def _user_data(elem):
    return [(item.get('code', ''), item.get('value', ''))
            for item in elem.findall('userData')]


def _marks(elem):
    return [MarkSegment(
        float(mark.attrib['sOffset']), mark.attrib['type'],
        weight=mark.get('weight'), color=mark.get('color'),
        material=mark.get('material'), width=_number(mark, 'width'),
        lane_change=mark.get('laneChange'), height=_number(mark, 'height'))
        for mark in elem.findall('roadMark')]


def _lane(elem, lane_id, inner, outer):
    return Lane(
        lane_id, elem.attrib['type'], elem.get('level') in ('true', '1'),
        elem.get('direction', 'standard'), inner, outer,
        _profile(elem, 'width', 'sOffset'),
        _profile(elem, 'border', 'sOffset'))


def _section(elem, road_id, index):
    prefix = f'{road_id}:{index}:'
    center = Boundary(prefix + '0')
    lanes = {}
    for side in ('center', 'left', 'right'):
        inner = center
        elements = elem.findall(f'{side}/lane')
        for item in sorted(elements, key=lambda e: abs(int(e.attrib['id']))):
            lane_id = int(item.attrib['id'])
            if lane_id in lanes:
                raise ValueError(f'duplicate lane ID {lane_id}')
            if ((side == 'left' and lane_id <= 0) or
                    (side == 'right' and lane_id >= 0) or
                    (side == 'center' and lane_id != 0)):
                raise ValueError(f'lane {lane_id} on wrong side {side}')
            outer = Boundary(prefix + str(lane_id)) if lane_id else center
            outer.marks = _marks(item)
            lanes[lane_id] = _lane(item, lane_id, inner, outer)
            inner = outer
    single_side = elem.get('singleSide')
    return LaneSection(float(elem.attrib['s']), center, lanes,
                       None if single_side is None else
                       single_side in ('true', '1'))


def _road(elem):
    road_id = elem.attrib['id']
    plan = [_geometry(g) for g in elem.findall('planView/geometry')]
    if not plan:
        raise ValueError('missing plan-view geometry')
    refline = RefLine(
        plan, _profile(elem, 'elevationProfile/elevation', 's'),
        _profile(elem, 'lateralProfile/superelevation', 's'))
    sections = elem.findall('lanes/laneSection')
    return Road(
        id=road_id, name=elem.get('name', ''),
        length=float(elem.attrib['length']),
        rule=elem.get('rule', 'RHT'), refline=refline,
        lane_offset=_profile(elem, 'lanes/laneOffset', 's'),
        sections=[_section(s, road_id, i) for i, s in enumerate(sections)],
        user_data=_user_data(elem))


def _header(elem):
    if elem is None:
        raise ValueError('missing <header>')
    offset = elem.find('offset')
    geo = (elem.findtext('geoReference') or '').strip()
    frame = Frame(geo or None,
                  None if offset is None else
                  _floats(offset, 'x', 'y', 'z', 'hdg'))
    return Header(int(elem.attrib['revMajor']), int(elem.attrib['revMinor']),
                  elem.get('name', ''), frame, version=elem.get('version', ''),
                  date=elem.get('date', ''), vendor=elem.get('vendor', ''),
                  north=_number(elem, 'north'), south=_number(elem, 'south'),
                  east=_number(elem, 'east'), west=_number(elem, 'west'),
                  user_data=_user_data(elem))


def _error_detail(exc):
    if isinstance(exc, KeyError):
        return f'missing attribute {exc.args[0]!r}'
    return str(exc)


def load(path) -> RoadMap:
    """Read a self-contained .xodr file and index its roads by string ID."""
    root = ET.parse(path).getroot()
    if root.tag != 'OpenDRIVE':
        raise ValueError(f'expected <OpenDRIVE>, found <{root.tag}>')
    includes = set(root.iter('include'))
    if includes.difference(root.findall('.//userData//include')):
        raise ValueError('external OpenDRIVE includes are unsupported')
    try:
        header = _header(root.find('header'))
    except (ValueError, KeyError) as exc:
        raise ValueError(f'OpenDRIVE header: {_error_detail(exc)}') from exc
    roads = _indexed(root, 'road', _road)
    return RoadMap(header, roads)


def _indexed(root, tag, read):
    records = {}
    for elem in root.findall(tag):
        try:
            record = read(elem)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"OpenDRIVE {tag} {elem.get('id')!r}: "
                             f"{_error_detail(exc)}") from exc
        if record.id in records:
            raise ValueError(f'duplicate {tag} ID {record.id!r}')
        records[record.id] = record
    return records

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
