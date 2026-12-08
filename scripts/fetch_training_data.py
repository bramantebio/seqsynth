"""Download and assemble the public DNA synthesis training dataset.

Combines two published academic benchmarks into ``data/training_data_combined.csv``:

1. Halper, Hossain & Salis (2020), *ACS Synthetic Biology* 9(7):1563–1571
   (``sb9b00460_si_002.xlsx`` via ACS Figshare; 1,073 clean deduplicated sequences).
2. Zheng et al. (2023), *Science China Life Sciences* 66(7):1615–1625
   (S-index ``1101 dataset.xlsx`` via GitHub; 1,101 sequences where ``Labels == 0``
   denotes successful synthesis and ``Labels == 1`` denotes synthesis failure).

Uses only the Python standard library (``urllib``, ``zipfile``, ``xml.etree.ElementTree``)
— no ``openpyxl`` or ``pandas`` required.
"""

from __future__ import annotations

import argparse
import csv
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

HALPER_URL = "https://ndownloader.figshare.com/files/23567800"
ZHENG_URL = "https://raw.githubusercontent.com/zyan-y/S-index/main/data/1101%20dataset.xlsx"

_XLSX_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL_ATTR = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_COL_RE = re.compile(r"^([A-Z]+)")
_VALID_BASES = frozenset("ACGT")


def _col_letters_to_index(letters: str) -> int:
    """Convert Excel column letters (e.g. 'A', 'AA') to a 0-based column index."""
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_sheets(xlsx_path: Path) -> dict[str, list[list[str]]]:
    """Parse all worksheets in an ``.xlsx`` file using only the Python standard library.

    Args:
        xlsx_path: Path to an ``.xlsx`` workbook.

    Returns:
        Mapping of worksheet name to list of string rows.
    """
    sheets: dict[str, list[list[str]]] = {}
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map: dict[str, str] = {
            rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root if "Id" in rel.attrib and "Target" in rel.attrib
        }

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_root.findall("s:si", _XLSX_NS):
                text = "".join(t.text or "" for t in si.findall(".//s:t", _XLSX_NS))
                shared_strings.append(text)

        for sheet_el in wb_root.findall(".//s:sheet", _XLSX_NS):
            sheet_name = sheet_el.attrib["name"]
            rel_id = sheet_el.attrib.get(_REL_ATTR, "")
            target = rel_map.get(rel_id, "")
            if not target:
                continue
            if not target.startswith("xl/"):
                target = "xl/" + target.lstrip("/")
            if target not in zf.namelist():
                continue

            sheet_root = ET.fromstring(zf.read(target))
            rows: list[list[str]] = []
            for row_el in sheet_root.findall(".//s:sheetData/s:row", _XLSX_NS):
                row_values: list[str] = []
                for cell_el in row_el.findall("s:c", _XLSX_NS):
                    ref = cell_el.attrib.get("r", "")
                    match = _COL_RE.match(ref)
                    if match:
                        col_idx = _col_letters_to_index(match.group(1))
                        while len(row_values) < col_idx:
                            row_values.append("")

                    cell_type = cell_el.attrib.get("t")
                    v_el = cell_el.find("s:v", _XLSX_NS)
                    if cell_type == "s" and v_el is not None and v_el.text is not None:
                        val = shared_strings[int(v_el.text)]
                    elif cell_type == "inlineStr":
                        is_el = cell_el.find("s:is", _XLSX_NS)
                        val = (
                            "".join(t.text or "" for t in is_el.findall(".//s:t", _XLSX_NS))
                            if is_el is not None
                            else ""
                        )
                    elif v_el is not None and v_el.text is not None:
                        val = v_el.text
                    else:
                        val = ""
                    row_values.append(val)
                if any(cell != "" for cell in row_values):
                    rows.append(row_values)
            sheets[sheet_name] = rows
    return sheets


def parse_halper_xlsx(xlsx_path: Path, min_length: int = 100) -> list[tuple[str, bool, str]]:
    """Extract ``(sequence, success, source)`` records from Halper et al. (2020) SI Table 2."""
    sheets = read_xlsx_sheets(xlsx_path)
    records: list[tuple[str, bool, str]] = []
    for sheet_name, rows in sheets.items():
        if not rows:
            continue
        header = [h.strip() for h in rows[0]]
        if "Sequence" not in header or "Status" not in header:
            continue
        seq_idx = header.index("Sequence")
        status_idx = header.index("Status")
        for row in rows[1:]:
            if len(row) <= max(seq_idx, status_idx):
                continue
            seq = row[seq_idx].strip().upper()
            status = row[status_idx].strip().lower()
            if len(seq) < min_length or not set(seq).issubset(_VALID_BASES):
                continue
            if status == "synthesized":
                success = True
            elif status == "canceled":
                success = False
            else:
                continue
            records.append((seq, success, f"halper2020:{sheet_name}"))
    return records


def parse_zheng_xlsx(xlsx_path: Path, min_length: int = 100) -> list[tuple[str, bool, str]]:
    """Extract ``(sequence, success, source)`` records from Zheng et al. (2023) S-index dataset.

    In the published S-index table, ``Labels == 0`` indicates a normal/synthesizable
    sequence and ``Labels == 1`` indicates a difficult/failed synthesis sequence.
    """
    sheets = read_xlsx_sheets(xlsx_path)
    records: list[tuple[str, bool, str]] = []
    for rows in sheets.values():
        if not rows:
            continue
        header = [h.strip() for h in rows[0]]
        if "Seqs" not in header or "Labels" not in header:
            continue
        seq_idx = header.index("Seqs")
        label_idx = header.index("Labels")
        for row in rows[1:]:
            if len(row) <= max(seq_idx, label_idx):
                continue
            seq = row[seq_idx].strip().upper()
            raw_label = row[label_idx].strip()
            if len(seq) < min_length or not set(seq).issubset(_VALID_BASES) or not raw_label:
                continue
            label_int = int(float(raw_label))
            if label_int not in (0, 1):
                continue
            # 0 = synthesizable (success=True), 1 = difficult/failed (success=False)
            records.append((seq, label_int == 0, "zheng2023"))
    return records


def build_combined_dataset(
    halper_xlsx: Path,
    zheng_xlsx: Path,
    min_length: int = 100,
) -> list[tuple[str, bool, str]]:
    """Parse and deduplicate both published benchmarks (keeping first occurrence)."""
    raw_records = parse_halper_xlsx(halper_xlsx, min_length=min_length) + parse_zheng_xlsx(
        zheng_xlsx, min_length=min_length
    )
    seen: set[str] = set()
    deduped: list[tuple[str, bool, str]] = []
    for seq, success, source in raw_records:
        if seq not in seen:
            seen.add(seq)
            deduped.append((seq, success, source))
    return deduped


def download_file(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` if not already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "seqsynth-data-fetcher/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        out.write(resp.read())
    return dest


def write_dataset_csv(records: list[tuple[str, bool, str]], output_csv: Path) -> None:
    """Write combined records to CSV."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sequence", "success", "source"])
        for seq, success, source in records:
            writer.writerow([seq, "True" if success else "False", source])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and assemble public DNA synthesis training data.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Output directory (gitignored).")
    parser.add_argument("--halper-xlsx", type=Path, default=None, help="Optional local path to sb9b00460_si_002.xlsx.")
    parser.add_argument("--zheng-xlsx", type=Path, default=None, help="Optional local path to sindex_1101.xlsx.")
    parser.add_argument("--min-length", type=int, default=100, help="Minimum valid DNA sequence length (default: 100).")
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    halper_path = args.halper_xlsx or download_file(HALPER_URL, data_dir / "sb9b00460_si_002.xlsx")
    zheng_path = args.zheng_xlsx or download_file(ZHENG_URL, data_dir / "sindex_1101.xlsx")

    records = build_combined_dataset(halper_path, zheng_path, min_length=args.min_length)
    output_csv = data_dir / "training_data_combined.csv"
    write_dataset_csv(records, output_csv)

    n_pos = sum(1 for _, ok, _ in records if ok)
    n_neg = len(records) - n_pos
    print(f"Wrote {len(records)} deduplicated sequences ({n_pos} success, {n_neg} failure) to {output_csv}")


if __name__ == "__main__":
    main()
