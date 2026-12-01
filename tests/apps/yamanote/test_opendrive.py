# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from solvcon.apps.yamanote import opendrive


CURVE = Path(__file__).parent / 'data' / 'opendrive_curve.xodr'


def test_read_curve_file():
    roadmap = opendrive.load(CURVE)
    assert isinstance(roadmap, opendrive.RoadMap)
    header = roadmap.header
    assert (header.rev_major, header.rev_minor, header.name) == (1, 8, 'curve')
    assert roadmap.frame == opendrive.Frame()
    assert roadmap.frame is header.frame
    assert list(roadmap.roads) == ['7']
    road = roadmap.roads['7']
    assert (road.id, road.name, road.length) == ('7', 'Bend', 130.0)
    assert road.rule == 'LHT'
    section, = road.sections
    assert section.s0 == 0.0
    assert section.lanes == {
        1: 'driving', 0: 'none', -1: 'driving', -2: 'biking'}
    assert road.geometries == [
        opendrive.Line(0, 30, 10, 20, 0.5),
        opendrive.Spiral(30, 40, 36.32704, 34.38276, 0.5, 0, 0.02),
        opendrive.Arc(70, 40, 68, 60, 0.9, 0.02),
        opendrive.ParamPoly3(110, 20, 90, 90, 1.7, 0, 20, 0, 0,
                             0, 0, 1, 0, 'normalized')]


def test_frame_and_section_offsets():
    root = ET.parse(CURVE).getroot()
    header = root.find('header')
    ET.SubElement(header, 'geoReference').text = ' +proj=tmerc '
    ET.SubElement(header, 'offset', x='10', y='-20', z='0', hdg='0.2')
    road = root.find('road')
    road.set('id', '007')
    sec = ET.SubElement(road.find('lanes'), 'laneSection', s='110')
    ET.SubElement(ET.SubElement(sec, 'left'), 'lane', id='1', type='rail')
    ET.SubElement(ET.SubElement(sec, 'center'), 'lane', id='0', type='none')
    geometry = road.find('planView/geometry')
    geometry.remove(geometry.find('line'))
    ET.SubElement(geometry, 'poly3', a='1', b='-2', c='3', d='-4')

    roadmap = opendrive.load(BytesIO(ET.tostring(root)))
    assert roadmap.header.geo_reference == '+proj=tmerc'
    assert roadmap.header.offset == (10, -20, 0, 0.2)
    road = roadmap.roads['007']
    assert [sec.s0 for sec in road.sections] == [0, 110]
    assert road.sections[1].lanes == {1: 'rail', 0: 'none'}
    assert road.geometries[0] == opendrive.Poly3(
        0, 30, 10, 20, 0.5, 1, -2, 3, -4)


@pytest.mark.parametrize(('old', 'new', 'message'), [
    ('OpenDRIVE', 'osm', 'expected <OpenDRIVE>'),
    ('<line/>', '<future/>', 'unknown plan geometry <future>'),
    ('<line/>', '', 'expected one shape'),
    ('<arc curvature="0.02"/>', '<arc/>', "missing attribute 'curvature'"),
    ('revMajor="1"', '', "header: missing attribute 'revMajor'"),
    ('length="130.0"', 'length="long"', 'road \'7\''),
    ('</OpenDRIVE>', '<include file="part.xodr"/></OpenDRIVE>', 'include'),
])
def test_unsupported_input(old, new, message):
    data = CURVE.read_bytes().replace(old.encode(), new.encode())
    with pytest.raises(ValueError, match=message):
        opendrive.load(BytesIO(data))


def test_keep_distinct_road_ids():
    root = ET.parse(CURVE).getroot()
    other = ET.parse(CURVE).getroot().find('road')
    other.set('id', '07')
    root.append(other)
    vendor = ET.SubElement(other, 'userData', code='vendor')
    ET.SubElement(vendor, 'include', name='drawing')
    assert list(opendrive.load(BytesIO(ET.tostring(root))).roads) == [
        '7', '07']


def test_blank_geo_reference():
    root = ET.parse(CURVE).getroot()
    ET.SubElement(root.find('header'), 'geoReference').text = ' \n '
    roadmap = opendrive.load(BytesIO(ET.tostring(root)))
    assert roadmap.frame.geo_reference is None


def test_duplicate_road_id():
    root = ET.parse(CURVE).getroot()
    root.append(root.find('road'))
    with pytest.raises(ValueError, match="duplicate road ID '7'"):
        opendrive.load(BytesIO(ET.tostring(root)))


@pytest.mark.parametrize(('lane_id', 'message'), [
    ('-1', 'duplicate lane ID -1'),
    ('2', 'lane 2 on wrong side right'),
])
def test_reject_invalid_lane_id(lane_id, message):
    root = ET.parse(CURVE).getroot()
    root.find(".//right/lane[@id='-2']").set('id', lane_id)
    with pytest.raises(ValueError, match=message):
        opendrive.load(BytesIO(ET.tostring(root)))


def test_profiles_and_shared_boundaries():
    road = opendrive.load(CURVE).roads['7']
    assert road.refline.plan is road.geometries
    assert road.refline.elevation.segs == [(0, 5, 0, 0.001, 0)]
    assert road.refline.superelevation.segs == [
        (30, 0, 0.001, 0, 0), (70, 0.04, 0, 0, 0)]
    sec = road.sections[0]
    assert sec.lane_records[-1].inner is sec.center
    assert sec.lane_records[1].inner is sec.center
    assert sec.lane_records[-2].inner is sec.lane_records[-1].outer
    assert sec.center.marks[0].type == 'broken'
    assert sec.lane_records[-2].border.segs[1] == (30, -4.5, -0.05, 0, 0)
    assert sec.lane_records[1].width.segs == [(0, 3, 0, 0, 0)]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
