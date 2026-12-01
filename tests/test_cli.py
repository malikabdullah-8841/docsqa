import json
from pathlib import Path

import pytest

from docsqa.cli import main


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCSQA_PROVIDER", "mock")


def test_ingest_then_ask(
    tmp_path: Path, example_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index = str(tmp_path / "index.json")
    assert main(["ingest", str(example_dir), "--index", index]) == 0
    assert "indexed 3 documents" in capsys.readouterr().out

    assert main(["ask", "Is shipping free?", "--index", index]) == 0
    out = capsys.readouterr().out
    assert "Sources:" in out
    assert "shipping.md" in out


def test_ask_json_output(
    tmp_path: Path, example_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index = str(tmp_path / "index.json")
    main(["ingest", str(example_dir), "--index", index])
    capsys.readouterr()

    assert main(["ask", "two-factor authentication", "--index", index, "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["citations"][0]["source"].endswith("accounts.txt")


def test_ask_without_index_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ask", "anything", "--index", str(tmp_path / "missing.json")]) == 1
    assert "run `docsqa ingest" in capsys.readouterr().err


def test_ingest_missing_path_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ingest", str(tmp_path / "nope")]) == 1
    assert "error:" in capsys.readouterr().err
