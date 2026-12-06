"""Build a reusable, no-price-assumptions CS3 cost workbook and CSV template.

The workbook is generated with Python's standard library so creation does not
require installing spreadsheet packages. Price and cache inputs remain blank
and explicitly pending until supplied from the CS3 material.
"""

import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from xml.etree.ElementTree import Element, SubElement, tostring


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "cs3_cost_calculator.csv"
XLSX_PATH = ROOT / "results" / "cs3_cost_calculator.xlsx"
MODEL = "openai/gpt-oss-20b"
PENDING = "PENDING_USER_INPUT"

INPUT_ROWS = [
    ("Title", "RecallBot V25 CS3 Cost Calculator"),
    ("Instructions", "Enter the official CS3 row, price values, cache terms, and actual usage. Blank/PENDING values intentionally suppress cost outputs."),
    ("Model row from CS3", PENDING),
    ("Input price per 1M tokens (USD)", None),
    ("Output price per 1M tokens (USD)", None),
    ("Cached input price per 1M tokens (USD)", None),
    ("Minimum cacheable prefix tokens", None),
    ("Cache eligibility confirmed (YES/NO)", PENDING),
    ("Official cache eligibility / discount conditions", PENDING),
    ("Daily users", 5000),
    ("Days per month", 30),
    ("Turns per conversation", 40),
    ("Currency", "USD"),
]

# Usage is per complete 40-turn conversation unless a column says per request.
# The trim and hybrid_mem rows remain blank until matching runs exist.
USAGE_ROWS = [
    {
        "config": "trim",
        "status": "PENDING_MEASURED_RUN",
        "run_id": "",
        "actual_provider_requests_per_conversation": None,
        "actual_input_tokens_per_conversation": None,
        "actual_output_tokens_per_conversation": None,
        "mean_input_tokens_per_request": None,
        "mean_output_tokens_per_request": None,
        "actual_cached_input_tokens_per_request": None,
        "measured_fixed_prefix_tokens": None,
        "configuration_cache_eligible": PENDING,
        "source": "No measured trim-strategy evaluation is available.",
    },
    {
        "config": "hybrid_mem",
        "status": "PENDING_MEASURED_RUN",
        "run_id": "",
        "actual_provider_requests_per_conversation": None,
        "actual_input_tokens_per_conversation": None,
        "actual_output_tokens_per_conversation": None,
        "mean_input_tokens_per_request": None,
        "mean_output_tokens_per_request": None,
        "actual_cached_input_tokens_per_request": None,
        "measured_fixed_prefix_tokens": None,
        "configuration_cache_eligible": PENDING,
        "source": "Awaiting the approved hybrid_mem evaluation.",
    },
    {
        "config": "hybrid_sem_reference_only",
        "status": "ACTUAL_REFERENCE_NOT_COST_TARGET",
        "run_id": "factmem_20261205T170000_a91c2e74",
        "actual_provider_requests_per_conversation": 31,
        "actual_input_tokens_per_conversation": 43765,
        "actual_output_tokens_per_conversation": 2980,
        "mean_input_tokens_per_request": "=IFERROR(E4/D4,\"\")",
        "mean_output_tokens_per_request": "=IFERROR(F4/D4,\"\")",
        "actual_cached_input_tokens_per_request": None,
        "measured_fixed_prefix_tokens": None,
        "configuration_cache_eligible": PENDING,
        "source": "Actual usage from the preserved hybrid_sem run; not trim/hybrid_mem.",
    },
]

INPUT_HEADERS = ["Input", "Value", "Status / notes"]
USAGE_HEADERS = [
    "Configuration", "Evidence status", "Run ID",
    "Actual provider requests / conversation",
    "Actual input tokens / conversation",
    "Actual output tokens / conversation",
    "Mean actual input tokens / request",
    "Mean actual output tokens / request",
    "Actual cached input tokens / request",
    "Measured fixed-prefix tokens",
    "Configuration cache eligibility (YES/NO)", "Evidence / missing data",
]
CALC_HEADERS = [
    "Configuration", "Requests / day", "Requests / month",
    "Projected input tokens / day", "Projected input tokens / month",
    "Projected output tokens / day", "Projected output tokens / month",
    "Projected cached input / day", "Projected cached input / month",
    "Cost / request without cache (USD)", "Daily cost without cache (USD)",
    "Monthly cost without cache (USD)", "Cache status",
    "Cost / request with cache (USD)", "Daily cost with cache (USD)",
    "Monthly cost with cache (USD)", "Monthly savings (USD)",
    "Savings percent", "Break-even / eligibility explanation",
]


def _col_name(number: int) -> str:
    result = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _cell_xml(ref: str, value, formula: bool = False) -> Element:
    cell = Element("c", {"r": ref})
    if formula:
        SubElement(cell, "f").text = str(value).lstrip("=")
        SubElement(cell, "v")
    elif isinstance(value, (int, float)):
        SubElement(cell, "v").text = str(value)
    elif value is not None:
        cell.set("t", "inlineStr")
        inline = SubElement(cell, "is")
        SubElement(inline, "t").text = str(value)
    return cell


def _sheet_xml(rows: list[list], formula_cells: set[tuple[int, int]] | None = None) -> bytes:
    formula_cells = formula_cells or set()
    ws = Element("worksheet", {"xmlns": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"})
    sheet_data = SubElement(ws, "sheetData")
    for row_number, values in enumerate(rows, start=1):
        row = SubElement(sheet_data, "row", {"r": str(row_number)})
        for column_number, value in enumerate(values, start=1):
            if value is None:
                continue
            ref = f"{_col_name(column_number)}{row_number}"
            row.append(_cell_xml(ref, value, (row_number, column_number) in formula_cells))
    return tostring(ws, encoding="utf-8", xml_declaration=True)


def _workbook_parts() -> dict[str, bytes]:
    input_rows = [INPUT_HEADERS]
    for number, (name, value) in enumerate(INPUT_ROWS, start=2):
        note = ""
        if name == "Input price per 1M tokens (USD)":
            note = PENDING
        elif name == "Output price per 1M tokens (USD)":
            note = PENDING
        elif name == "Cached input price per 1M tokens (USD)":
            note = PENDING
        elif name == "Minimum cacheable prefix tokens":
            note = PENDING
        elif name == "Official cache eligibility / discount conditions":
            note = "Do not assume discount or eligibility"
        input_rows.append([name, value, note])

    usage_rows = [USAGE_HEADERS]
    for row_number, item in enumerate(USAGE_ROWS, start=2):
        usage_rows.append([
            item["config"], item["status"], item["run_id"],
            item["actual_provider_requests_per_conversation"],
            item["actual_input_tokens_per_conversation"],
            item["actual_output_tokens_per_conversation"],
            f'=IFERROR(E{row_number}/D{row_number},"")' if item["mean_input_tokens_per_request"] is not None else None,
            f'=IFERROR(F{row_number}/D{row_number},"")' if item["mean_output_tokens_per_request"] is not None else None,
            item["actual_cached_input_tokens_per_request"],
            item["measured_fixed_prefix_tokens"],
            item["configuration_cache_eligible"], item["source"],
        ])

    calc_rows = [CALC_HEADERS]
    formula_cells: set[tuple[int, int]] = set()
    for row_number, usage_row in enumerate(range(2, 2 + len(USAGE_ROWS)), start=2):
        formulas = [
            f'=IF(OR(Usage!D{usage_row}="",Usage!D{usage_row}="{PENDING}"),"",Usage!D{usage_row}*Inputs!$B$11)',
            f'=IF(B{row_number}="","",B{row_number}*Inputs!$B$12)',
            f'=IF(OR(Usage!E{usage_row}="",Usage!E{usage_row}="{PENDING}"),"",Usage!E{usage_row}*Inputs!$B$11)',
            f'=IF(D{row_number}="","",D{row_number}*Inputs!$B$12)',
            f'=IF(OR(Usage!F{usage_row}="",Usage!F{usage_row}="{PENDING}"),"",Usage!F{usage_row}*Inputs!$B$11)',
            f'=IF(F{row_number}="","",F{row_number}*Inputs!$B$12)',
            f'=IF(OR(Usage!I{usage_row}="",Usage!I{usage_row}="{PENDING}"),"",Usage!I{usage_row}*B{row_number})',
            f'=IF(H{row_number}="","",H{row_number}*Inputs!$B$12)',
            f'=IF(OR(Inputs!$B$5="",Inputs!$B$6="",Usage!G{usage_row}="",Usage!H{usage_row}=""),"{PENDING}",(Usage!G{usage_row}*Inputs!$B$5+Usage!H{usage_row}*Inputs!$B$6)/1000000)',
            f'=IF(OR(J{row_number}="",B{row_number}=""),"{PENDING}",J{row_number}*B{row_number})',
            f'=IF(OR(J{row_number}="",C{row_number}=""),"{PENDING}",J{row_number}*C{row_number})',
            f'=IF(Inputs!$B$9="NO","NOT_ELIGIBLE",IF(OR(Inputs!$B$9<>"YES",Inputs!$B$8="",Usage!J{usage_row}="",Usage!K{usage_row}<>"YES",Usage!I{usage_row}=""),"{PENDING}",IF(Usage!J{usage_row}<Inputs!$B$8,"BELOW_THRESHOLD","ELIGIBLE")))',
            f'=IF(M{row_number}="NOT_ELIGIBLE",J{row_number},IF(M{row_number}="BELOW_THRESHOLD",J{row_number},IF(M{row_number}="ELIGIBLE",IF(OR(Inputs!$B$5="",Inputs!$B$6="",Inputs!$B$7=""),"{PENDING}",((Usage!G{usage_row}-Usage!I{usage_row})*Inputs!$B$5+Usage!I{usage_row}*Inputs!$B$7+Usage!H{usage_row}*Inputs!$B$6)/1000000),"{PENDING}")))',
            f'=IF(OR(N{row_number}="",N{row_number}="{PENDING}"),"{PENDING}",N{row_number}*B{row_number})',
            f'=IF(OR(N{row_number}="",N{row_number}="{PENDING}"),"{PENDING}",N{row_number}*C{row_number})',
            f'=IF(OR(L{row_number}="{PENDING}",P{row_number}="{PENDING}"),"{PENDING}",L{row_number}-P{row_number})',
            f'=IF(OR(Q{row_number}="{PENDING}",L{row_number}=0),"{PENDING}",Q{row_number}/L{row_number})',
            f'=IF(M{row_number}="NOT_ELIGIBLE","Cache not eligible; full input price applies",IF(M{row_number}="BELOW_THRESHOLD","Fixed prefix is below cache threshold",IF(M{row_number}="ELIGIBLE",IF(Inputs!$B$7<Inputs!$B$5,"Eligible and cached unit price is lower","Eligible, but no unit-price savings"),"Eligibility/pricing/usage inputs pending")))',
        ]
        calc_rows.append([USAGE_ROWS[usage_row - 2]["config"], *formulas])
        for col in range(2, 20):
            formula_cells.add((row_number, col))

    sheets = {
        "xl/worksheets/sheet1.xml": _sheet_xml(input_rows),
        "xl/worksheets/sheet2.xml": _sheet_xml(usage_rows, {
            (4, 7), (4, 8),
        }),
        "xl/worksheets/sheet3.xml": _sheet_xml(calc_rows, formula_cells),
    }
    workbook = Element("workbook", {
        "xmlns": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "xmlns:r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    })
    sheets_node = SubElement(workbook, "sheets")
    for index, name in enumerate(("Inputs", "Usage", "Calculator"), start=1):
        SubElement(sheets_node, "sheet", {
            "name": name, "sheetId": str(index),
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id": f"rId{index}",
        })
    calc = SubElement(workbook, "calcPr", {"calcMode": "auto", "fullCalcOnLoad": "1", "forceFullCalc": "1"})
    rels = Element("Relationships", {"xmlns": "http://schemas.openxmlformats.org/package/2006/relationships"})
    for index in range(1, 4):
        SubElement(rels, "Relationship", {
            "Id": f"rId{index}",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
            "Target": f"worksheets/sheet{index}.xml",
        })
    SubElement(rels, "Relationship", {
        "Id": "rId4",
        "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles",
        "Target": "styles.xml",
    })
    workbook_rels = tostring(rels, encoding="utf-8", xml_declaration=True)
    root_rels = Element("Relationships", {"xmlns": "http://schemas.openxmlformats.org/package/2006/relationships"})
    SubElement(root_rels, "Relationship", {
        "Id": "rId1",
        "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
        "Target": "xl/workbook.xml",
    })
    content_types = Element("Types", {"xmlns": "http://schemas.openxmlformats.org/package/2006/content-types"})
    SubElement(content_types, "Default", {"Extension": "rels", "ContentType": "application/vnd.openxmlformats-package.relationships+xml"})
    SubElement(content_types, "Default", {"Extension": "xml", "ContentType": "application/xml"})
    SubElement(content_types, "Override", {"PartName": "/xl/workbook.xml", "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"})
    for index in range(1, 4):
        SubElement(content_types, "Override", {"PartName": f"/xl/worksheets/sheet{index}.xml", "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"})
    SubElement(content_types, "Override", {"PartName": "/xl/styles.xml", "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"})

    styles = b'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts><fills count="1"><fill><patternFill patternType="none"/></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'''
    return {
        "[Content_Types].xml": tostring(content_types, encoding="utf-8", xml_declaration=True),
        "_rels/.rels": tostring(root_rels, encoding="utf-8", xml_declaration=True),
        "xl/workbook.xml": tostring(workbook, encoding="utf-8", xml_declaration=True),
        "xl/_rels/workbook.xml.rels": workbook_rels,
        **sheets,
        "xl/styles.xml": styles,
    }


def generate_csv(path: Path = CSV_PATH) -> None:
    headers = [
        "configuration", "evidence_status", "run_id",
        "actual_provider_requests_per_40_turn_conversation",
        "actual_input_tokens_per_conversation", "actual_output_tokens_per_conversation",
        "mean_actual_input_tokens_per_request", "mean_actual_output_tokens_per_request",
        "actual_cached_input_tokens_per_request", "measured_fixed_prefix_tokens",
        "cache_eligibility_confirmed", "daily_users", "days_per_month",
        "projected_daily_input_tokens", "projected_monthly_input_tokens",
        "projected_daily_output_tokens", "projected_monthly_output_tokens",
        "input_price_per_million_usd", "output_price_per_million_usd",
        "cached_input_price_per_million_usd", "minimum_cacheable_prefix_tokens",
        "per_request_cost_without_cache_usd", "daily_cost_without_cache_usd",
        "monthly_cost_without_cache_usd", "cache_status",
        "per_request_cost_with_cache_usd", "daily_cost_with_cache_usd",
        "monthly_cost_with_cache_usd", "monthly_savings_usd",
        "savings_percent", "break_even_explanation", "status_or_missing_inputs",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for item in USAGE_ROWS:
            measured = item["status"] == "ACTUAL_REFERENCE_NOT_COST_TARGET"
            input_tokens = item["actual_input_tokens_per_conversation"]
            output_tokens = item["actual_output_tokens_per_conversation"]
            writer.writerow({
                "configuration": item["config"],
                "evidence_status": item["status"],
                "run_id": item["run_id"],
                "actual_provider_requests_per_40_turn_conversation": item["actual_provider_requests_per_conversation"] if measured else PENDING,
                "actual_input_tokens_per_conversation": input_tokens if measured else PENDING,
                "actual_output_tokens_per_conversation": output_tokens if measured else PENDING,
                "mean_actual_input_tokens_per_request": f"=E{USAGE_ROWS.index(item)+2}/D{USAGE_ROWS.index(item)+2}" if measured else PENDING,
                "mean_actual_output_tokens_per_request": f"=F{USAGE_ROWS.index(item)+2}/D{USAGE_ROWS.index(item)+2}" if measured else PENDING,
                "actual_cached_input_tokens_per_request": PENDING,
                "measured_fixed_prefix_tokens": PENDING,
                "cache_eligibility_confirmed": PENDING,
                "daily_users": 5000,
                "days_per_month": 30,
                "projected_daily_input_tokens": f"=E{USAGE_ROWS.index(item)+2}*5000" if measured else PENDING,
                "projected_monthly_input_tokens": f"=E{USAGE_ROWS.index(item)+2}*5000*30" if measured else PENDING,
                "projected_daily_output_tokens": f"=F{USAGE_ROWS.index(item)+2}*5000" if measured else PENDING,
                "projected_monthly_output_tokens": f"=F{USAGE_ROWS.index(item)+2}*5000*30" if measured else PENDING,
                "input_price_per_million_usd": PENDING,
                "output_price_per_million_usd": PENDING,
                "cached_input_price_per_million_usd": PENDING,
                "minimum_cacheable_prefix_tokens": PENDING,
                "per_request_cost_without_cache_usd": f'=IF(OR(R{USAGE_ROWS.index(item)+2}="{PENDING}",S{USAGE_ROWS.index(item)+2}="{PENDING}",G{USAGE_ROWS.index(item)+2}="{PENDING}",H{USAGE_ROWS.index(item)+2}="{PENDING}"),"{PENDING}",(G{USAGE_ROWS.index(item)+2}*R{USAGE_ROWS.index(item)+2}+H{USAGE_ROWS.index(item)+2}*S{USAGE_ROWS.index(item)+2})/1000000)',
                "daily_cost_without_cache_usd": f'=IF(OR(V{USAGE_ROWS.index(item)+2}="{PENDING}",D{USAGE_ROWS.index(item)+2}="{PENDING}"),"{PENDING}",V{USAGE_ROWS.index(item)+2}*D{USAGE_ROWS.index(item)+2}*L{USAGE_ROWS.index(item)+2})',
                "monthly_cost_without_cache_usd": f'=IF(OR(V{USAGE_ROWS.index(item)+2}="{PENDING}",D{USAGE_ROWS.index(item)+2}="{PENDING}"),"{PENDING}",V{USAGE_ROWS.index(item)+2}*D{USAGE_ROWS.index(item)+2}*L{USAGE_ROWS.index(item)+2}*M{USAGE_ROWS.index(item)+2})',
                "cache_status": f'=IF(K{USAGE_ROWS.index(item)+2}="NO","NOT_ELIGIBLE",IF(OR(K{USAGE_ROWS.index(item)+2}<>"YES",I{USAGE_ROWS.index(item)+2}="{PENDING}",J{USAGE_ROWS.index(item)+2}="{PENDING}",U{USAGE_ROWS.index(item)+2}="{PENDING}"),"{PENDING}",IF(J{USAGE_ROWS.index(item)+2}<U{USAGE_ROWS.index(item)+2},"BELOW_THRESHOLD","ELIGIBLE")))',
                "per_request_cost_with_cache_usd": f'=IF(OR(Y{USAGE_ROWS.index(item)+2}="NOT_ELIGIBLE",Y{USAGE_ROWS.index(item)+2}="BELOW_THRESHOLD"),V{USAGE_ROWS.index(item)+2},IF(Y{USAGE_ROWS.index(item)+2}="ELIGIBLE",IF(T{USAGE_ROWS.index(item)+2}="{PENDING}","{PENDING}",((G{USAGE_ROWS.index(item)+2}-I{USAGE_ROWS.index(item)+2})*R{USAGE_ROWS.index(item)+2}+I{USAGE_ROWS.index(item)+2}*T{USAGE_ROWS.index(item)+2}+H{USAGE_ROWS.index(item)+2}*S{USAGE_ROWS.index(item)+2})/1000000),"{PENDING}"))',
                "daily_cost_with_cache_usd": f'=IF(OR(Z{USAGE_ROWS.index(item)+2}="{PENDING}",D{USAGE_ROWS.index(item)+2}="{PENDING}"),"{PENDING}",Z{USAGE_ROWS.index(item)+2}*D{USAGE_ROWS.index(item)+2}*L{USAGE_ROWS.index(item)+2})',
                "monthly_cost_with_cache_usd": f'=IF(OR(Z{USAGE_ROWS.index(item)+2}="{PENDING}",D{USAGE_ROWS.index(item)+2}="{PENDING}"),"{PENDING}",Z{USAGE_ROWS.index(item)+2}*D{USAGE_ROWS.index(item)+2}*L{USAGE_ROWS.index(item)+2}*M{USAGE_ROWS.index(item)+2})',
                "monthly_savings_usd": f'=IF(OR(X{USAGE_ROWS.index(item)+2}="{PENDING}",AB{USAGE_ROWS.index(item)+2}="{PENDING}"),"{PENDING}",X{USAGE_ROWS.index(item)+2}-AB{USAGE_ROWS.index(item)+2})',
                "savings_percent": f'=IF(OR(AC{USAGE_ROWS.index(item)+2}="{PENDING}",X{USAGE_ROWS.index(item)+2}=0),"{PENDING}",AC{USAGE_ROWS.index(item)+2}/X{USAGE_ROWS.index(item)+2})',
                "break_even_explanation": f'=IF(Y{USAGE_ROWS.index(item)+2}="NOT_ELIGIBLE","Cache not eligible; full input price applies",IF(Y{USAGE_ROWS.index(item)+2}="BELOW_THRESHOLD","Fixed prefix is below cache threshold",IF(Y{USAGE_ROWS.index(item)+2}="ELIGIBLE",IF(T{USAGE_ROWS.index(item)+2}<R{USAGE_ROWS.index(item)+2},"Eligible and cached unit price is lower","Eligible, but no unit-price savings"),"Eligibility/pricing/usage inputs pending")))',
                "status_or_missing_inputs": item["source"] + " Official CS3 prices/cache terms are missing.",
            })


def generate_xlsx(path: Path = XLSX_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for name, content in _workbook_parts().items():
            archive.writestr(name, content)


def main() -> int:
    generate_csv()
    generate_xlsx()
    print(f"Created {CSV_PATH}")
    print(f"Created {XLSX_PATH}")
    print("Prices and cache eligibility remain PENDING_USER_INPUT.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
