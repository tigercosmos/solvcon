# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Read a self-contained OpenDRIVE file into road and junction records."""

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
class SpeedLimit:
    s_offset: float
    max: float | str
    unit: str | None = None


@dataclass
class AccessRule:
    s_offset: float
    rule: str
    restrictions: list[str] = field(default_factory=list)


@dataclass
class LaneLink:
    predecessors: list[int] = field(default_factory=list)
    successors: list[int] = field(default_factory=list)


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
    link: LaneLink = field(default_factory=LaneLink)
    speed: list[SpeedLimit] = field(default_factory=list)
    access: list[AccessRule] = field(default_factory=list)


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
class RoadLink:
    element_type: str
    element_id: str
    contact_point: str | None = None
    element_s: float | None = None
    element_dir: str | None = None


@dataclass
class RoadType:
    s: float
    type: str
    country: str | None = None
    speed: SpeedLimit | None = None


@dataclass
class Connection:
    id: str
    incoming_road: str
    connecting_road: str | None = None
    contact_point: str | None = None
    lane_links: list[tuple[int, int]] = field(default_factory=list)
    type: str | None = None
    linked_road: str | None = None


@dataclass
class Junction:
    id: str
    name: str = ''
    type: str | None = None
    connections: list[Connection] = field(default_factory=list)


@dataclass
class RoadObject:
    id: str
    s: float
    t: float
    z_offset: float = 0.0
    hdg: float = 0.0
    orientation: str = 'none'
    type: str = ''
    subtype: str | None = None
    name: str = ''
    length: float | None = None
    width: float | None = None
    height: float | None = None
    radius: float | None = None


@dataclass
class Structure:
    kind: str
    id: str
    s: float
    length: float
    type: str = ''
    name: str = ''


@dataclass
class Signal:
    id: str
    s: float
    t: float
    z_offset: float = 0.0
    h_offset: float = 0.0
    type: str = '-1'
    subtype: str = '-1'
    country: str | None = None
    dynamic: bool = False
    orientation: str = '+'
    validity: list[tuple[int, int]] = field(default_factory=list)
    attrs: dict[str, str] = field(default_factory=dict)


@dataclass
class SignalReference:
    signal_id: str
    s: float
    t: float
    orientation: str = '+'
    validity: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Regulation:
    id: str
    kind: str
    roles: dict[str, list[Lane | Boundary | Signal]] = field(
        default_factory=dict)
    anchor: Signal | None = None
    attrs: dict[str, str] = field(default_factory=dict)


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
    junction: str | None = None
    predecessor: RoadLink | None = None
    successor: RoadLink | None = None
    road_type: list[RoadType] = field(default_factory=list)
    objects: list[RoadObject] = field(default_factory=list)
    structures: list[Structure] = field(default_factory=list)
    signals: list[Signal] = field(default_factory=list)
    signal_refs: list[SignalReference] = field(default_factory=list)

    @property
    def geometries(self):
        return self.refline.plan


@dataclass
class RoadMap:
    header: Header
    roads: dict[str, Road]
    junctions: dict[str, Junction] = field(default_factory=dict)
    # None lets the view derive rules from signals and lane validity.
    regulations: dict[str, Regulation] | None = None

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


def _road_link(elem):
    if elem is None:
        return None
    return RoadLink(elem.attrib['elementType'], elem.attrib['elementId'],
                    elem.get('contactPoint'), _number(elem, 'elementS'),
                    elem.get('elementDir'))


def _profile(elem, path, start):
    return PiecewisePoly3([_floats(part, start, 'a', 'b', 'c', 'd')
                           for part in elem.findall(path)])


def _user_data(elem):
    return [(item.get('code', ''), item.get('value', ''))
            for item in elem.findall('userData')]


def _speed(elem):
    maximum = elem.attrib['max']
    if maximum not in ('no limit', 'undefined'):
        maximum = float(maximum)
    return SpeedLimit(_number(elem, 'sOffset', 0.0), maximum,
                      elem.get('unit'))


def _road_type(elem):
    speed = elem.find('speed')
    return RoadType(float(elem.attrib['s']), elem.attrib['type'],
                    elem.get('country'),
                    None if speed is None else _speed(speed))


def _access(elem):
    restrictions = [item.attrib['type'] for item in elem.findall(
        'restriction')]
    if 'restriction' in elem.attrib:
        restrictions.insert(0, elem.attrib['restriction'])
    return AccessRule(float(elem.attrib['sOffset']),
                      elem.get('rule', 'allow'), restrictions)


def _marks(elem):
    return [MarkSegment(
        float(mark.attrib['sOffset']), mark.attrib['type'],
        weight=mark.get('weight'), color=mark.get('color'),
        material=mark.get('material'), width=_number(mark, 'width'),
        lane_change=mark.get('laneChange'), height=_number(mark, 'height'))
        for mark in elem.findall('roadMark')]


def _lane(elem, lane_id, inner, outer):
    link = LaneLink(
        [int(e.attrib['id']) for e in elem.findall('link/predecessor')],
        [int(e.attrib['id']) for e in elem.findall('link/successor')])
    return Lane(
        lane_id, elem.attrib['type'], elem.get('level') in ('true', '1'),
        elem.get('direction', 'standard'), inner, outer,
        _profile(elem, 'width', 'sOffset'),
        _profile(elem, 'border', 'sOffset'),
        link, [_speed(e) for e in elem.findall('speed')],
        [_access(e) for e in elem.findall('access')])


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


def _validity(elem):
    return [(int(v.attrib['fromLane']), int(v.attrib['toLane']))
            for v in elem.findall('validity')]


def _signal(elem):
    return Signal(
        elem.attrib['id'], *_floats(elem, 's', 't'),
        z_offset=_number(elem, 'zOffset', 0.0),
        h_offset=_number(elem, 'hOffset', 0.0),
        type=elem.get('type', '-1'), subtype=elem.get('subtype', '-1'),
        country=elem.get('country'),
        dynamic=elem.get('dynamic') in ('yes', 'true', '1'),
        orientation=elem.get('orientation', '+'), validity=_validity(elem),
        attrs=dict(elem.attrib))


def _signal_ref(elem):
    return SignalReference(elem.attrib['id'], *_floats(elem, 's', 't'),
                           elem.get('orientation', '+'), _validity(elem))


def _object(elem):
    return RoadObject(
        elem.attrib['id'], *_floats(elem, 's', 't'),
        z_offset=_number(elem, 'zOffset', 0.0), hdg=_number(elem, 'hdg', 0.0),
        orientation=elem.get('orientation', 'none'), type=elem.get('type', ''),
        subtype=elem.get('subtype'), name=elem.get('name', ''),
        length=_number(elem, 'length'), width=_number(elem, 'width'),
        height=_number(elem, 'height'), radius=_number(elem, 'radius'))


def _structure(elem):
    return Structure(elem.tag, elem.attrib['id'],
                     *_floats(elem, 's', 'length'), elem.get('type', ''),
                     elem.get('name', ''))


def _road(elem):
    road_id = elem.attrib['id']
    plan = [_geometry(g) for g in elem.findall('planView/geometry')]
    if not plan:
        raise ValueError('missing plan-view geometry')
    refline = RefLine(
        plan, _profile(elem, 'elevationProfile/elevation', 's'),
        _profile(elem, 'lateralProfile/superelevation', 's'))
    junction = elem.get('junction', '-1')
    sections = elem.findall('lanes/laneSection')
    return Road(
        id=road_id, name=elem.get('name', ''),
        length=float(elem.attrib['length']),
        junction=None if junction == '-1' else junction,
        rule=elem.get('rule', 'RHT'), refline=refline,
        predecessor=_road_link(elem.find('link/predecessor')),
        successor=_road_link(elem.find('link/successor')),
        road_type=[_road_type(t) for t in elem.findall('type')],
        lane_offset=_profile(elem, 'lanes/laneOffset', 's'),
        sections=[_section(s, road_id, i) for i, s in enumerate(sections)],
        objects=[_object(o) for o in elem.findall('objects/object')],
        structures=[_structure(o) for o in elem.findall('objects/*')
                    if o.tag in ('bridge', 'tunnel')],
        signals=[_signal(s) for s in elem.findall('signals/signal')],
        signal_refs=[_signal_ref(s) for s in elem.findall(
            'signals/signalReference')], user_data=_user_data(elem))


def _junction(elem):
    if elem.get('type') == 'crossing':
        raise ValueError('crossing junctions are unsupported')
    if (elem.get('type') == 'virtual' or
            elem.find("connection[@type='virtual']") is not None):
        raise ValueError('virtual junctions are unsupported')
    connections = []
    for conn in elem.findall('connection'):
        lane_links = [(int(link.attrib['from']), int(link.attrib['to']))
                      for link in conn.findall('laneLink')]
        connections.append(Connection(
            id=conn.attrib['id'], incoming_road=conn.attrib['incomingRoad'],
            connecting_road=conn.get('connectingRoad'),
            contact_point=conn.get('contactPoint'), lane_links=lane_links,
            type=conn.get('type'), linked_road=conn.get('linkedRoad')))
    return Junction(elem.attrib['id'], elem.get('name', ''),
                    elem.get('type'), connections)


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
    junctions = _indexed(root, 'junction', _junction)
    return RoadMap(header, roads, junctions)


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
