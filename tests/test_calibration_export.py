"""Only temporary workbooks and generated geometries are used."""

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
import pytest
from pyFAI.integrator.azimuthal import AzimuthalIntegrator
from pyFAI.io.ponifile import PoniFile

from giwaxs_agent.tools.io_tools import load_calibration, save_calibration

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_poni_from_excel.py"
COLUMNS = ("sample", "pixel_x_um", "pixel_y_um", "distance_mm", "wavelength_A",
           "center_x", "center_y", "tilt_rot_deg", "tilt_angle_deg")
ROW = ("fixture", 80, 120, 230, 1.21, 711, 244, 37, 6)


def reference():
    ai = AzimuthalIntegrator()
    ai.setFit2D(directDist=230, centerX=711, centerY=244, tilt=6, tiltPlanRotation=37,
                pixelX=80, pixelY=120, wavelength=1.21)
    return ai


@pytest.fixture
def excel():
    pytest.importorskip("openpyxl")
    return runpy.run_path(str(SCRIPT))


def workbook(root, *rows):
    import openpyxl
    path = root / "calibration.xlsx"
    book = openpyxl.Workbook()
    for row in rows:
        book.active.append(row)
    book.save(path)
    book.close()
    return path


def test_save_round_trip_and_existing_files_are_preserved(tmp_path):
    path = tmp_path / "first.poni"
    original = reference()
    assert save_calibration(original, str(path)) == str(path)
    before = path.read_bytes()
    loaded = load_calibration(str(path))
    for key in ("dist", "poni1", "poni2", "rot1", "rot2", "rot3", "pixel1", "pixel2", "wavelength"):
        assert getattr(loaded["ai"], key) == pytest.approx(getattr(original, key), abs=1e-18)
    with pytest.raises(FileExistsError):
        save_calibration(original, str(path))
    link = tmp_path / "alias.poni"
    link.symlink_to(path)
    with pytest.raises(FileExistsError):
        save_calibration(original, str(link))
    assert link.is_symlink() and path.read_bytes() == before


def test_only_one_concurrent_export_wins(tmp_path):
    path = tmp_path / "result.poni"

    def run(value):
        original = reference()
        original.wavelength = value * 1e-10
        try:
            save_calibration(original, str(path))
        except FileExistsError:
            return None
        return value

    with ThreadPoolExecutor(max_workers=4) as pool:
        winners = [r for r in pool.map(run, (1.2, 1.3, 1.4, 1.5)) if r is not None]
    assert len(winners) == 1
    assert load_calibration(str(path))["wavelength"] == pytest.approx(winners[0])
    assert list(tmp_path.iterdir()) == [path]


def test_failed_or_changed_serialization_leaves_no_final_file(tmp_path):
    target = tmp_path / "new.poni"
    write = PoniFile.write

    def shifted(poni, stream):
        other = reference()
        other.poni1 += 0.002
        write(PoniFile(other), stream)

    def broken(poni, stream):
        stream.write("partial")
        raise OSError("synthetic interruption")

    for writer, error in ((shifted, ValueError), (broken, OSError)):
        with patch.object(PoniFile, "write", writer), pytest.raises(error):
            save_calibration(reference(), str(target))
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("tilt,rotation", [(0, 37), (6, 37), (9, -70), (4, 180)])
def test_fit2d_direct_distance_beam_center_and_pixel_order(excel, tmp_path, tilt, rotation):
    record = dict(zip(COLUMNS, (*ROW[:7], rotation, tilt)))
    path = tmp_path / "geometry.poni"
    excel["build_poni"](record, path)
    ai = load_calibration(str(path))["ai"]
    assert ai.pixel1 == pytest.approx(120e-6, abs=1e-15)
    assert ai.pixel2 == pytest.approx(80e-6, abs=1e-15)
    angle, direction = map(math.radians, (tilt, rotation))
    assert ai.dist == pytest.approx(0.230 * math.cos(angle))
    offset = 0.230 * math.sin(angle)
    assert ai.poni1 == pytest.approx(244 * 120e-6 - offset * math.sin(direction))
    assert ai.poni2 == pytest.approx(711 * 80e-6 - offset * math.cos(direction))
    assert ai.wavelength == pytest.approx(1.21e-10, abs=1e-18)
    if not tilt:
        np.testing.assert_allclose([ai.rot1, ai.rot2, ai.rot3], 0, atol=1e-12)
    fit2d = ai.getFit2D()
    for name, value in (("directDist", 230), ("centerX", 711), ("centerY", 244), ("tilt", tilt)):
        assert fit2d[name] == pytest.approx(value, abs=1e-6)


def test_zero_centres_and_explicit_group_headers_survive_excel(excel, tmp_path):
    path = workbook(tmp_path, COLUMNS, ["FA基"], ["group"], (*ROW[:5], 0, 0, 0, 0))
    records = excel["parse_calibration"](str(path))
    assert len(records) == 1
    row = records[0]
    assert row["group"] == "FA基" and row["subgroup"] == "group"
    assert row["center_x"] == row["center_y"] == 0
    ai = excel["build_poni"](row, tmp_path / "center.poni")
    assert ai.poni1 == ai.poni2 == 0


@pytest.mark.parametrize("index,value", [
    (0, None), (1, None), (2, None), (3, 0), (4, 0), (2, -1), (4, "NaN"),
    (3, "inf"), (4, True), (5, None), (6, "=A2"), (7, None), (8, 90), (8, None),
])
def test_bad_cell_cannot_shift_columns_or_publish_a_partial_batch(excel, tmp_path, index, value):
    malformed = ["second", *ROW[1:], 99]
    malformed[index] = value
    path = workbook(tmp_path, COLUMNS, ROW, malformed)
    with pytest.raises(ValueError, match=rf"3.*{COLUMNS[index]}"):
        excel["parse_calibration"](str(path))
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        excel["main"]([str(path), "--output-dir", str(output)])
    assert error.value.code == 2
    assert not output.exists()


def test_existing_or_duplicate_destination_blocks_the_batch_before_any_writes(excel, tmp_path):
    out = tmp_path / "already"
    out.mkdir()
    path = workbook(tmp_path, ROW, ["later", *ROW[1:]])
    existing = out / "later.poni"
    existing.write_bytes(b"original")
    with pytest.raises(SystemExit) as error:
        excel["main"]([str(path), "--output-dir", str(out)])
    assert error.value.code == 2
    assert existing.read_bytes() == b"original" and list(out.iterdir()) == [existing]

    path = workbook(tmp_path, ["one/row", *ROW[1:]], ["one row", *ROW[1:]])
    new = tmp_path / "new"
    with pytest.raises(SystemExit) as error:
        excel["main"]([str(path), "--output-dir", str(new)])
    assert error.value.code == 2
    assert not new.exists()


def test_conversion_uses_the_requested_sheet_and_preserves_source(excel, tmp_path, capsys):
    import openpyxl

    path = tmp_path / "source.xlsx"
    book = openpyxl.Workbook()
    book.active.append(["not", "a", "calibration"])
    sheet = book.create_sheet("conversion")
    sheet.append(COLUMNS)
    sheet.append(["第一 行", *ROW[1:], "notes"])
    sheet.append(["第二 行", 100, 125, 220, 1.0, 0, 100, 0, 0])
    book.save(path)
    book.close()
    before = path.read_bytes()
    output = tmp_path / "new"
    argv = [str(path), "--sheet", "conversion", "--output-dir", str(output)]
    excel["main"](argv)
    assert "第一" not in capsys.readouterr().out
    assert path.read_bytes() == before
    assert sorted(p.name for p in output.iterdir()) == ["第一-行.poni", "第二-行.poni"]
    assert load_calibration(str(output / "第二-行.poni"))["geometry_params"]["poni2"] == 0
    saved = {p.name: p.read_bytes() for p in output.iterdir()}
    with pytest.raises(SystemExit):
        excel["main"](argv)
    assert saved == {p.name: p.read_bytes() for p in output.iterdir()}


def test_missing_sheet_and_no_records_fail_clearly(excel, tmp_path):
    path = workbook(tmp_path, COLUMNS, ["heading"])
    with pytest.raises(ValueError, match="Worksheet"):
        excel["parse_calibration"](str(path), "missing")
    with pytest.raises(ValueError, match="No complete"):
        excel["parse_calibration"](str(path))
