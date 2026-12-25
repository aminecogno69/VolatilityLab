"""The rehearsal of the intraday study, on a few small invented assets."""

import re
from pathlib import Path

import pandas as pd
import pytest

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"
SMALL = {"TRAIN_SIZE": 250, "SMALLEST_SAMPLE": 150, "SLOWEST": 10, "FEWEST_DATES": 150}


@pytest.fixture(scope="module")
def rehearsed(tmp_path_factory):
    """A rehearsal in this process, with the small settings of the tests."""
    folder = tmp_path_factory.mktemp("rehearsal")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(FOLDER)
        import intraday_rehearsal as rehearsal
        import intraday_study as study

        text = study.PROTOCOL.read_text()
        for name, value in SMALL.items():
            patch.setattr(study, name, value)
            text = re.sub(rf"^(\| `{name}` \|) \S+ \|", rf"\1 {value} |", text, flags=re.MULTILINE)
        protocol = folder / "protocol.md"
        protocol.write_text(text)
        patch.setattr(study, "PROTOCOL", protocol)
        starts = dict.fromkeys(rehearsal.FIRST, "2024-12-02")
        size = rehearsal.Size(
            {
                "stocks": ["STK01", "STK02", "STK03"],
                "forex": ["FX1", "FX2", "FX3"],
                "futures": ["ES", "CL", "NG"],
            },
            starts,
            dict.fromkeys(rehearsal.MINUTES, 395),
        )

        def call(arguments) -> str:
            try:
                study.main(arguments)
            except SystemExit as error:
                return str(error)
            return ""

        done, found = rehearsal.rehearse(folder / "study", size=size, jobs=1, call=call)
        yield rehearsal, folder / "study", done, found


def test_the_rehearsal_goes_from_the_archives_to_the_report(rehearsed) -> None:
    _, _, done, found = rehearsed
    assert [(name, detail) for name, passed, detail in done if not passed] == []
    assert sum("refuses" in name for name, _, _ in done) == 6
    assert len(found) == 9


def test_the_audit_sees_a_conclusion_that_does_not_follow_from_the_tables(rehearsed) -> None:
    rehearsal, folder, _, _ = rehearsed
    path = folder / "output/verdicts.csv"
    before = path.read_text()
    table = pd.read_csv(path)
    table.loc[4, "conclusion"] = "worse"
    table.to_csv(path, index=False)
    failed = [name for name, passed, _ in rehearsal.audit(folder / "output") if not passed]
    path.write_text(before)
    assert failed == ["The nine conclusions, found again"]


def test_the_audit_sees_a_day_that_left_without_a_flag(rehearsed) -> None:
    rehearsal, folder, _, _ = rehearsed
    path = folder / "output/flags.csv"
    before = path.read_text()
    table = pd.read_csv(path)
    table[table["verdict"] != "suspect"].to_csv(path, index=False)
    failed = [name for name, passed, _ in rehearsal.audit(folder / "output") if not passed]
    path.write_text(before)
    assert failed == ["The second one leaves out the suspect days too"]
