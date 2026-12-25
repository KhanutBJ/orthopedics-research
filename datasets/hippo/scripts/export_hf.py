"""Export HIPPO's frozen v0.1.0 CSVs to patient-grouped Hugging Face Parquet."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": (65, 197), "validation": (14, 42), "test": (14, 42)}
CONDITIONS = {
    (load, interface)
    for load in ("axial_1800N", "oblique_1800N")
    for interface in ("compliant", "stiff")
}
STRING_FIELDS = {
    "patient_id", "design_id", "load", "interface", "split",
    "geometry_sha256", "simulation_scope",
}
MESH_ENDPOINTS = "sensitive_endpoints_2_to_0p4mm"
MESH_WINNER = "patient_shielding_winner_changed_2_to_0p4mm"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_index(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {(row["patient_id"], row["design_id"]): row for row in rows}
    require(len(indexed) == len(rows), f"Duplicate design in {path.name}")
    return indexed


def read_source(root):
    manifest = read_index(root / "design_manifest.csv")
    quality = read_index(root / "quality_flags.csv")
    split_members = json.loads((root / "patient_splits_0p4mm.json").read_text())
    require(set(split_members) == set(SPLITS), "Unexpected split names")
    split_by_patient = {}
    for split, patients in split_members.items():
        require(len(patients) == SPLITS[split][0], f"Wrong case count for {split}")
        for patient in patients:
            require(patient not in split_by_patient, f"Repeated case {patient}")
            split_by_patient[patient] = split
    require(manifest.keys() == quality.keys(), "Manifest and quality keys differ")
    require(len(manifest) == 281, "Unexpected design count")
    require({p for p, _ in manifest} == set(split_by_patient), "Split coverage differs")
    return manifest, quality, split_by_patient


def column_type(name):
    if name in STRING_FIELDS or name in {"family", MESH_ENDPOINTS}:
        return pa.string()
    if name == MESH_WINNER:
        return pa.bool_()
    if name == "stem_voxel_count":
        return pa.int64()
    return pa.float64()


def export(root, output):
    manifest, quality, split_by_patient = read_source(root)
    grouped = {split: [] for split in SPLITS}
    columns = None
    for (patient, design), entry in sorted(manifest.items()):
        key = f"{patient}/{design}"
        path = root / "whole_pore" / "0.4mm" / patient / f"{design}.csv"
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == entry["csv_sha256"], f"Digest mismatch: {key}")
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
        if columns is None:
            columns = reader.fieldnames
        require(reader.fieldnames == columns, f"Schema mismatch: {key}")
        rows = list(reader)
        require(
            len(rows) == 4 and {(r["load"], r["interface"]) for r in rows} == CONDITIONS,
            f"Incomplete or repeated conditions: {key}",
        )
        split = split_by_patient[patient]
        flags = quality[patient, design]
        require(flags["split"] == split and flags[MESH_WINNER] in {"True", "False"},
                f"Quality flags mismatch: {key}")
        for row in rows:
            require(
                row["patient_id"] == patient and row["design_id"] == design
                and row["split"] == entry["split"] == split
                and row["geometry_sha256"] == entry["geometry_sha256"]
                and row["mesh_mm"] == "0.4",
                f"Release identity mismatch: {key}",
            )
            record = {}
            for name, value in row.items():
                if name in STRING_FIELDS:
                    record[name] = value
                elif name == "stem_voxel_count":
                    record[name] = int(value)
                else:
                    number = float(value)
                    require(math.isfinite(number), f"Nonfinite {name}: {key}")
                    record[name] = number
            record["family"] = entry["family"]
            record[MESH_ENDPOINTS] = flags[MESH_ENDPOINTS]
            record[MESH_WINNER] = flags[MESH_WINNER] == "True"
            grouped[split].append(record)
    schema = pa.schema([
        pa.field(name, column_type(name), nullable=False)
        for name in (*columns, "family", MESH_ENDPOINTS, MESH_WINNER)
    ])
    for split, (patients, designs) in SPLITS.items():
        rows = grouped[split]
        require(
            len({r["patient_id"] for r in rows}) == patients
            and len({(r["patient_id"], r["design_id"]) for r in rows}) == designs
            and len(rows) == 4 * designs,
            f"Unexpected coverage for {split}",
        )
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in grouped.items():
        destination = output / f"{split}.parquet"
        pending = destination.with_suffix(".parquet.tmp")
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, pending, compression="zstd")
        require(pq.read_table(pending).equals(table), f"Parquet readback mismatch: {split}")
        pending.replace(destination)
        print(f"{split}: {len(rows)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "hf" / "data")
    export(ROOT, parser.parse_args().output)
