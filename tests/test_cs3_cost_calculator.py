import csv
from zipfile import ZipFile

from src.cs3_cost_calculator import generate_csv, generate_xlsx


def test_cs3_workbook_contains_recalculating_formulas_and_pending_prices(tmp_path):
    path = tmp_path / "cost.xlsx"
    generate_xlsx(path)

    with ZipFile(path) as workbook:
        assert workbook.testzip() is None
        inputs = workbook.read("xl/worksheets/sheet1.xml").decode("utf-8")
        calculator = workbook.read("xl/worksheets/sheet3.xml").decode("utf-8")
        content_types = workbook.read("[Content_Types].xml").decode("utf-8")
        workbook_xml = workbook.read("xl/workbook.xml").decode("utf-8")

    assert "PENDING_USER_INPUT" in inputs
    assert "Monthly cost with cache" in calculator
    assert "<f>" in calculator
    assert "Inputs!$B$5" in calculator
    assert "1000000" in calculator
    assert "forceFullCalc=\"1\"" in workbook_xml
    assert "spreadsheetml.sheet.main+xml" in content_types


def test_cs3_csv_keeps_missing_official_prices_and_target_usage_pending(tmp_path):
    path = tmp_path / "cost.csv"
    generate_csv(path)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    by_config = {row["configuration"]: row for row in rows}
    assert by_config["trim"]["actual_input_tokens_per_conversation"] == "PENDING_USER_INPUT"
    assert by_config["hybrid_mem"]["input_price_per_million_usd"] == "PENDING_USER_INPUT"
    assert by_config["hybrid_sem_reference_only"]["actual_input_tokens_per_conversation"] == "43765"
    assert by_config["hybrid_sem_reference_only"]["monthly_cost_without_cache_usd"].startswith("=IF(")
    assert by_config["hybrid_sem_reference_only"]["per_request_cost_without_cache_usd"].startswith("=IF(")
    assert by_config["hybrid_sem_reference_only"]["monthly_cost_with_cache_usd"].startswith("=IF(")
