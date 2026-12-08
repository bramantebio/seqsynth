"""Offline unit tests for scripts/fetch_training_data.py pure-stdlib xlsx parser."""

from __future__ import annotations

import csv
import importlib.util
import zipfile
from pathlib import Path
from typing import Any


def _load_fetch_module() -> Any:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "fetch_training_data.py"
    spec = importlib.util.spec_from_file_location("fetch_training_data", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_minimal_xlsx(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    """Create a minimal valid OpenXML .xlsx workbook using sharedStrings + sheet XML."""
    shared_strings: list[str] = []
    ss_index: dict[str, int] = {}

    def _intern(text: str) -> int:
        if text not in ss_index:
            ss_index[text] = len(shared_strings)
            shared_strings.append(text)
        return ss_index[text]

    wb_sheets_xml: list[str] = []
    rels_xml: list[str] = []
    sheet_files: dict[str, str] = {}

    for idx, (sheet_name, rows) in enumerate(sheets.items(), start=1):
        rid = f"rId{idx}"
        wb_sheets_xml.append(f'<sheet name="{sheet_name}" sheetId="{idx}" r:id="{rid}"/>')
        rels_xml.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )
        row_xml_parts: list[str] = []
        for r_idx, row in enumerate(rows, start=1):
            cells: list[str] = []
            for c_idx, val in enumerate(row):
                col_letter = chr(ord("A") + c_idx)
                cell_ref = f"{col_letter}{r_idx}"
                if val.isdigit():
                    cells.append(f'<c r="{cell_ref}"><v>{val}</v></c>')
                else:
                    s_id = _intern(val)
                    cells.append(f'<c r="{cell_ref}" t="s"><v>{s_id}</v></c>')
            row_xml_parts.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
        sheet_files[f"xl/worksheets/sheet{idx}.xml"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{''.join(row_xml_parts)}</sheetData>"
            "</worksheet>"
        )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{''.join(wb_sheets_xml)}</sheets>"
        "</workbook>"
    )
    rels_doc = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(rels_xml)}"
        "</Relationships>"
    )
    sst_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        + "".join(f"<si><t>{s}</t></si>" for s in shared_strings)
        + "</sst>"
    )

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_doc)
        zf.writestr("xl/sharedStrings.xml", sst_xml)
        for fname, content in sheet_files.items():
            zf.writestr(fname, content)


def test_parse_and_deduplicate_mock_xlsx(tmp_path: Path) -> None:
    mod = _load_fetch_module()

    seq_ok = "ACGT" * 30  # 120 bp
    seq_fail = "GGCC" * 30  # 120 bp
    seq_short = "ACGT" * 10  # 40 bp -> filtered out
    seq_corrupt = ("ACGT" * 28) + "NNN?"  # invalid bases -> filtered out
    seq_z_ok = "ATGC" * 30  # 120 bp (zheng label 0 -> success=True)
    seq_z_fail = "TACG" * 30  # 120 bp (zheng label 1 -> success=False)

    halper_path = tmp_path / "halper.xlsx"
    _write_minimal_xlsx(
        halper_path,
        {
            "Experimental data": [
                ["Name", "Sequence", "Status"],
                ["s1", seq_fail.lower(), "Canceled"],
                ["s1_dup", seq_fail, "Synthesized"],  # duplicate -> first occurrence (False) kept
                ["s2", seq_ok, "Synthesized"],
                ["s_short", seq_short, "Synthesized"],
                ["s_bad", seq_corrupt, "Synthesized"],
            ],
        },
    )

    zheng_path = tmp_path / "zheng.xlsx"
    _write_minimal_xlsx(
        zheng_path,
        {
            "Sheet2": [
                ["Seqs", "Labels", "Length"],
                [seq_z_ok, "0", "120"],
                [seq_z_fail, "1", "120"],
                [seq_ok, "1", "120"],  # duplicate of Halper seq_ok -> ignored
            ],
        },
    )

    records = mod.build_combined_dataset(halper_path, zheng_path, min_length=100)
    by_seq = {seq: ok for seq, ok, _ in records}

    assert len(records) == 4
    assert by_seq[seq_fail] is False
    assert by_seq[seq_ok] is True
    assert by_seq[seq_z_ok] is True
    assert by_seq[seq_z_fail] is False

    out_csv = tmp_path / "combined.csv"
    mod.write_dataset_csv(records, out_csv)
    with out_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert rows[0]["sequence"] == seq_fail
    assert rows[0]["success"] == "False"
