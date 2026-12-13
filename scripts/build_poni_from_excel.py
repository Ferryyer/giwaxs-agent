#!/usr/bin/env python3
"""Convert user-supplied Fit2D spreadsheet rows to new pyFAI calibration files."""

import argparse
from contextlib import closing
import math
import os
from pathlib import Path
import re
import sys
import unicodedata
from zipfile import BadZipFile

import openpyxl
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from giwaxs_agent.tools.io_tools import save_calibration

COLUMNS = ("sample", "pixel_x_um", "pixel_y_um", "distance_mm", "wavelength_A",
           "center_x", "center_y", "tilt_rot_deg", "tilt_angle_deg")
POSITIVE = frozenset(("pixel_x_um", "pixel_y_um", "distance_mm", "wavelength_A"))


def _measurements(record, location):
    values = {}
    for field in COLUMNS[1:]:
        raw = record.get(field)
        try:
            if isinstance(raw, bool):
                raise ValueError
            value = float(raw)
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"{location} needs a numeric {field}") from None
        if not math.isfinite(value):
            raise ValueError(f"{location} needs a finite {field}")
        if field in POSITIVE and value <= 0:
            raise ValueError(f"{location} needs a positive {field}")
        if field == "tilt_angle_deg" and abs(value) >= 90:
            raise ValueError(f"{location} needs tilt_angle_deg strictly between -90 and 90")
        values[field] = value
    return values


def parse_calibration(excel_path: str, sheet_name: str | None = None) -> list[dict]:
    """Read fixed columns A–I without collapsing blank cells or guessing defaults."""
    records = []
    group = subgroup = ""
    with closing(openpyxl.load_workbook(excel_path, read_only=True, data_only=False)) as book:
        if sheet_name is not None and sheet_name not in book.sheetnames:
            raise ValueError("Worksheet not found")
        sheet = book[sheet_name] if sheet_name is not None else book.active
        if sheet is None:
            raise ValueError("No active worksheet")
        for number, fields in enumerate(sheet.iter_rows(values_only=True), 1):
            if all(v is None for v in fields):
                continue
            cells = fields[:len(COLUMNS)]
            label = "" if cells[0] is None else str(cells[0]).strip()
            if not label or label.startswith("="):
                raise ValueError(f"Row {number} requires a sample name in column A")
            if all(v is None for v in fields[1:]) and isinstance(cells[0], str):
                if label in ("FA基", "MA基", "PbI2"):
                    group, subgroup = label, ""
                else:
                    subgroup = label
                continue
            if tuple(str(v).strip().casefold() for v in cells) == tuple(k.casefold() for k in COLUMNS):
                continue
            values = _measurements(dict(zip(COLUMNS, cells)), f"Row {number}")
            records.append({"sample": label, "group": group, "subgroup": subgroup, **values})
    if not records:
        raise ValueError("No complete Fit2D rows in columns A–I")
    return records


def build_poni(record: dict, output_path: Path):
    """Use Fit2D direct distance, fast-axis X, slow-axis Y and both tilt angles."""
    values = _measurements(record, "Calibration")
    ai = AzimuthalIntegrator()
    ai.setFit2D(
        directDist=values["distance_mm"],
        centerX=values["center_x"],
        centerY=values["center_y"],
        tilt=values["tilt_angle_deg"],
        tiltPlanRotation=values["tilt_rot_deg"],
        pixelX=values["pixel_x_um"],
        pixelY=values["pixel_y_um"],
        wavelength=values["wavelength_A"],
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(ai, str(output_path))
    return ai


def _destinations(records, directory):
    names = set()
    for index, record in enumerate(records, 1):
        label = unicodedata.normalize("NFC", record["sample"])
        stem = re.sub(r"[^\w.-]+", "-", label).strip("-._") or f"calibration-{index}"
        output = directory / f"{stem}.poni"
        if stem.casefold() in names:
            raise ValueError(f"Duplicate output name at record {index}. Use distinct sample names.")
        if os.path.lexists(output):
            raise FileExistsError(f"Output for record {index} exists. Choose a new directory.")
        names.add(stem.casefold())
        yield output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excel", help="Fit2D spreadsheet with nine fields in columns A–I")
    parser.add_argument("--sheet", help="Worksheet name (default is the active sheet)")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data" / "calibration",
                        help="Destination for new .poni files. Existing files are never replaced.")
    args = parser.parse_args(argv)
    try:
        records = parse_calibration(args.excel, args.sheet)
        paths = list(_destinations(records, args.output_dir))
        built = {}
        for record, path in zip(records, paths, strict=True):
            build_poni(record, path)
            built[path.stem] = record
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    except (OSError, BadZipFile, openpyxl.utils.exceptions.InvalidFileException) as exc:
        parser.error(f"Cannot complete calibration export ({type(exc).__name__}). Check the workbook and output directory.")
    print(f"Saved and verified {len(built)} new .poni files.")
    return built, records


if __name__ == "__main__":
    main()
