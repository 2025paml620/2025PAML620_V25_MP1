from pathlib import Path

from src.evaluate_retrieval import OUTPUT_PATH, QUESTIONS_PATH, resolve_evaluation_paths


def test_default_retrieval_paths_remain_historical():
    questions, output = resolve_evaluation_paths(QUESTIONS_PATH, OUTPUT_PATH)
    assert questions == (Path(__file__).resolve().parents[1] / "data" / "kb_questions.json").resolve()
    assert output == (Path(__file__).resolve().parents[1] / "results" / "hit_rate.csv").resolve()


def test_v2_dataset_can_write_to_separate_output(tmp_path):
    questions, output = resolve_evaluation_paths(
        Path("data/kb_questions_v2.json"), Path("results/hit_rate_v2.csv")
    )
    root = Path(__file__).resolve().parents[1]
    assert questions == (root / "data" / "kb_questions_v2.json").resolve()
    assert output == (root / "results" / "hit_rate_v2.csv").resolve()
    assert output != (root / "results" / "hit_rate.csv").resolve()


def test_absolute_retrieval_paths_are_preserved(tmp_path):
    questions = tmp_path / "questions.json"
    output = tmp_path / "hit_rate.csv"
    assert resolve_evaluation_paths(questions, output) == (questions, output)
