#!/usr/bin/env python3
"""Build .poni files from a user-provided calibration spreadsheet."""
import argparse
import re
import sys
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))

import openpyxl
from pyFAI.integrator.azimuthal import AzimuthalIntegrator


def parse_calibration(excel_path: str, sheet_name: str | None = None) -> list[dict]:
    """Parse the calibration Excel into structured records."""
    wb = openpyxl.load_workbook(excel_path)
    ws = wb[sheet_name] if sheet_name else wb.active
    rows = list(ws.iter_rows(values_only=True))

    records = []
    current_group = None
    current_subgroup = None

    for row in rows:
        vals = [v for v in row if v is not None]
        if not vals:
            continue

        first = str(vals[0]).strip() if vals[0] else ''

        # Check if this is a group header
        if first in ('FA基', 'MA基', 'PbI2') and len(vals) == 1:
            current_group = first
            continue

        # Check if this is a subgroup header (no numeric data)
        if len(vals) == 1 and first not in ('FA基', 'MA基', 'PbI2') and not any(c.isdigit() for c in first if c not in '.-'):
            current_subgroup = first
            continue

        # Must be a data row
        if len(vals) >= 8:
            try:
                record = {
                    'sample': str(vals[0]).strip(),
                    'group': current_group or '',
                    'subgroup': current_subgroup or '',
                    'pixel_x_um': float(vals[1]) if vals[1] else 73.24219,
                    'pixel_y_um': float(vals[2]) if vals[2] else 73.24219,
                    'distance_mm': float(vals[3]) if vals[3] else None,
                    'wavelength_A': float(vals[4]) if vals[4] else 1.24,
                    'center_x': float(vals[5]) if vals[5] else 1536,
                    'center_y': float(vals[6]) if vals[6] else 1536,
                    'tilt_rot_deg': float(vals[7]) if vals[7] else 0.0,
                    'tilt_angle_deg': float(vals[8]) if vals[8] else 0.0,
                }
                if record['distance_mm'] is not None:
                    records.append(record)
            except (ValueError, TypeError, IndexError):
                continue

    return records


def build_poni(record: dict, output_path: Path):
    """Build a .poni file from calibration record.

    Fit2D tilt parameters:
    - tilt_rotation: rotation of the tilt plane (degrees)
    - tilt_angle: angle of detector tilt (degrees)

    Convert to pyFAI rot1, rot2, rot3 (radians):
    - rot1: rotation around axis 1 (horizontal) — related to tilt_angle * cos(tilt_rotation)
    - rot2: rotation around axis 2 (vertical) — related to tilt_angle * sin(tilt_rotation)
    - rot3: rotation around beam axis — related to tilt_rotation
    """
    dist_m = record['distance_mm'] * 1e-3
    px = record['pixel_x_um'] * 1e-6
    py = record['pixel_y_um'] * 1e-6
    poni1 = record['center_x'] * px
    poni2 = record['center_y'] * py
    wl_m = record['wavelength_A'] * 1e-10

    # Convert Fit2D tilt to pyFAI rotations
    tilt_rot_rad = np.radians(record['tilt_rot_deg'])
    tilt_angle_rad = np.radians(record['tilt_angle_deg'])

    # pyFAI convention: rot1 ~ pitch, rot2 ~ yaw, rot3 ~ roll
    rot1 = tilt_angle_rad * np.cos(tilt_rot_rad)
    rot2 = tilt_angle_rad * np.sin(tilt_rot_rad)
    rot3 = tilt_rot_rad

    ai = AzimuthalIntegrator(
        dist=dist_m, poni1=poni1, poni2=poni2,
        rot1=rot1, rot2=rot2, rot3=rot3,
        pixel1=px, pixel2=py,
        wavelength=wl_m,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ai.save(str(output_path))
    return ai


def main():
    parser = argparse.ArgumentParser(
        description="Convert calibration rows from Excel to pyFAI .poni files."
    )
    parser.add_argument("excel", help="Calibration spreadsheet supplied by the user")
    parser.add_argument("--sheet", help="Worksheet name; defaults to the active sheet")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT / "data" / "calibration",
        help="Directory for generated .poni files",
    )
    args = parser.parse_args()

    records = parse_calibration(args.excel, args.sheet)
    print(f"Parsed {len(records)} calibration records from Excel\n")

    # Print summary
    for r in records:
        print(f"{r['sample']:<25s} dist={r['distance_mm']:7.1f}mm  "
              f"λ={r['wavelength_A']:.4f}Å  "
              f"center=({r['center_x']:7.1f},{r['center_y']:7.1f})  "
              f"tilt=({r['tilt_rot_deg']:.1f}°,{r['tilt_angle_deg']:.3f}°)  "
              f"[{r['group']}/{r['subgroup']}]")

    print(f"\n{'='*60}")
    print(f"Building .poni files...")

    built = {}
    for r in records:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", r["sample"]).strip("-._")
        if not safe_name:
            safe_name = f"calibration-{len(built) + 1}"
        name = f"{safe_name}.poni"
        build_poni(r, args.output_dir / name)
        built[safe_name] = r

    print(f"\nAll .poni files saved to: {args.output_dir}")
    print(f"Total: {len(built)}")

    return built, records


if __name__ == "__main__":
    built, all_records = main()
