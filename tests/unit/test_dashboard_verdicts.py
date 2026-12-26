"""A cell of the scores never says more than ``Evaluation.compare`` does."""

import hashlib
import io
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volatilitylab.core import ModelError
from volatilitylab.dashboard import score_table, write_dashboard
from volatilitylab.forecasting import (
    Comparison,
    DieboldMariano,
    Evaluation,
    SubsamplingTest,
    range_variance,
    walk_forward,
)
from volatilitylab.market_data import load_sample
from volatilitylab.regimes import RegimeModel
from volatilitylab.volatility import EWMA, GARCHModel, HARModel, HistoricalVolatility

ROOT = Path(__file__).parents[2]
PUBLISHED = ROOT / "experiments/volatility_forecasting/published/results.csv"
WORDS = {"title": "A study", "source": "Tests", "limits": ["Not a real market"]}
OLD = [
    *("measure", "loss", "horizon", "model", "forecasts", "first", "last"),
    *("score", "difference", "p_value", "confidence"),
]
NEW = ["cautious_p_value", "blocks_p_value", "memory", "answer"]


def benchmark(folder: Path, results: pd.DataFrame, part: str = "benchmark", **more) -> list[dict]:
    """The model, the tone, the words and the reasons of each row that the page received."""
    arguments = {"results": results} if part == "benchmark" else more
    page = write_dashboard(folder / "page.html", **WORDS, **arguments)
    block = re.search(
        r'<script type="application/json" id="data">(.*?)</script>', page.read_text("utf-8"), re.S
    )
    table = json.loads(block[1])[part]
    table = table["scores"] if part == "study" else table
    found = []
    for row in table["rows"]:
        fields = row[len(table["settings"]) :]
        verdict, reasons = fields[-2:]
        tone, text = (None, None) if verdict is None else table["verdicts"][verdict]
        model = table["models"][fields[0]]
        found.append({"model": model, "tone": tone, "text": text, "reasons": reasons})
    return found


def row(**changes: object) -> pd.DataFrame:
    """A reference, and one model that a complete and valid verdict finds better."""
    values = {
        "loss": "qlike",
        "horizon": 1,
        "model": "two",
        "forecasts": 2000,
        "score": 0.9,
        "difference": -0.1,
        "p_value": 0.01,
        "cautious_p_value": 0.02,
        "blocks_p_value": 0.03,
        "memory": 0.1,
        "answer": "gap",
    } | changes
    reference = {name: values[name] for name in ("loss", "horizon", "forecasts")}
    return pd.DataFrame([reference | {"model": "one", "score": 1.0}, values])[list(values)]


def said(folder: Path, results: pd.DataFrame) -> tuple[str, str]:
    """The tone and the words of the only model that is not the reference."""
    reference, model = benchmark(folder, results)
    assert (reference["tone"], reference["text"], reference["reasons"]) == (None, None, [])
    return model["tone"], model["text"]


# What each state says


def test_a_confirmed_gap_has_a_colour_and_a_direction(tmp_path: Path) -> None:
    assert said(tmp_path, row()) == ("gain", "gap found: lower loss")
    assert said(tmp_path, row(difference=0.1)) == ("loss", "gap found: higher loss")


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"forecasts": 999}, "not reliable: too few forecasts"),
        ({"memory": 0.21}, "not reliable: the gap lasts"),
        ({"blocks_p_value": 0.06}, "not reliable: tests disagree"),
        (
            {"forecasts": 500, "memory": 0.3, "blocks_p_value": 0.06},
            "not reliable: too few forecasts, the gap lasts, tests disagree",
        ),
    ],
)
def test_a_small_p_value_without_a_reliable_answer_has_no_colour(
    changes: dict, text: str, tmp_path: Path
) -> None:
    results = row(answer="not reliable", p_value=0.0001, **changes)
    assert said(tmp_path, results) == ("", text)


def test_no_gap_found_has_no_colour(tmp_path: Path) -> None:
    results = row(answer="no gap", p_value=0.5, cautious_p_value=0.5, blocks_p_value=0.5)
    assert said(tmp_path, results) == ("", "no gap found")


@pytest.mark.parametrize("blank", [None, np.nan, ""])
def test_the_mse_is_never_checked(blank: object, tmp_path: Path) -> None:
    results = row(loss="mse", p_value=1e-9, answer=blank)
    assert said(tmp_path, results) == ("", "not checked")


def test_a_table_with_p_values_only_is_not_checked(tmp_path: Path) -> None:
    results = row(p_value=1e-9).drop(columns=NEW)
    assert said(tmp_path, results) == ("", "not checked")
    # The other tests do not replace the answer that is missing.
    assert said(tmp_path, row().drop(columns="answer")) == ("", "not checked")


# What a table does not say is never invented


def test_a_missing_reason_is_not_invented(tmp_path: Path) -> None:
    bare = row(answer="not reliable").drop(columns=NEW[:3])
    assert said(tmp_path, bare) == ("", "not reliable: reason not given")
    # The number of forecasts alone is a known reason, and there can be others.
    _, model = benchmark(tmp_path, bare.assign(forecasts=600))
    assert model["text"] == "not reliable: too few forecasts"
    assert model["reasons"] == [
        "600 forecasts are fewer than 1,000",
        "the results do not give every test, so there can be other reasons",
    ]
    # Empty details do not say that the tests were impossible.
    empty = row(answer="not reliable", **dict.fromkeys(NEW[:3]))
    assert said(tmp_path, empty) == ("", "not reliable: reason not given")


def test_impossible_tests_are_recognised_from_the_numbers_that_are_there(tmp_path: Path) -> None:
    empty = {"answer": "not reliable", **dict.fromkeys(NEW[:3])}
    none = ("", "not tested: too few forecasts")
    few = ("", "not reliable: too few forecasts")
    assert said(tmp_path, row(forecasts=224, **empty)) == none
    assert said(tmp_path, row(forecasts=225, **empty)) == few
    # Forecasts of 21 periods cover 20 periods more than their number.
    assert said(tmp_path, row(forecasts=419, horizon=21, **empty)) == none
    assert said(tmp_path, row(forecasts=421, horizon=21, **empty)) == few
    assert said(tmp_path, row(forecasts=1500, horizon=63, **empty)) == none
    # Without the horizon, nobody knows whether the tests were possible.
    assert said(tmp_path, row(forecasts=224, **empty).assign(horizon="short")) == few


def test_the_reasons_are_those_of_the_library(tmp_path: Path) -> None:
    """Every combination of the criteria, compared with the class that makes the answers."""
    p_values = (0.01, 0.049999, 0.05, 0.5)
    shared = {"first": "two", "second": "one", "loss": "qlike", "mean_difference": -0.1}
    rows, expected = [], []
    for count, memory in itertools.product((225, 999, 1000, 2000), (-0.1, 0.2, 0.2001, 0.9)):
        for usual, cautious, blocks in itertools.product(p_values, repeat=3):
            tests = [
                DieboldMariano(**shared, statistic=0.0, p_value=p, observations=count, degrees=8)
                for p in (usual, cautious)
            ]
            found = Comparison(
                *tests,
                blocks=SubsamplingTest(**shared, p_value=blocks, observations=count, block=1),
                memory=memory,
                lag=max(1, count // 20),
            )
            given = {"forecasts": count, "memory": memory, "p_value": usual}
            given |= {"cautious_p_value": cautious, "blocks_p_value": blocks}
            pair = row(**given, answer=found.answer)
            rows.append(pair.assign(case=len(rows))[["case", *pair.columns]])
            expected.append(found)
    shown = benchmark(tmp_path, pd.concat(rows))[1::2]
    for model, found in zip(shown, expected, strict=True):
        assert tuple(model["reasons"]) == found.reasons
        assert bool(model["tone"]) == (found.answer == "gap")
        assert model["text"].startswith(found.answer)
    assert {found.answer for found in expected} == {"gap", "no gap", "not reliable"}


# Verdicts that cannot be true


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"answer": "banana"}, "not an answer of Evaluation.compare"),
        ({"answer": "Gap"}, "not an answer of Evaluation.compare"),
        ({"answer": True}, "not an answer of Evaluation.compare"),
        ({"p_value": 0.21}, "p_value is 0.21"),
        ({"p_value": 0.05}, "p_value is 0.05"),
        ({"cautious_p_value": 0.21}, "cautious_p_value is 0.21"),
        ({"blocks_p_value": 0.21}, "blocks_p_value is 0.21"),
        ({"memory": 0.4}, "memory is 0.4"),
        ({"forecasts": 999}, "forecasts is 999"),
        ({"difference": 0.0}, "difference is 0"),
        ({"horizon": 63, "forecasts": 1500}, "too few for the three tests"),
        ({"answer": "no gap"}, "p_value is 0.01"),
        ({"answer": "not reliable"}, "nothing in the row is a reason"),
        ({"loss": "mse"}, "only reads QLIKE"),
        ({"loss": "mae"}, "only reads QLIKE"),
        ({"p_value": 1.2}, "not a probability"),
        ({"memory": -7.0}, "not an autocorrelation"),
        ({"forecasts": -5}, "not a number of forecasts"),
        ({"forecasts": np.inf}, "not a number of forecasts"),
        ({"answer": "not reliable", "forecasts": 100}, "too few for the three tests"),
        ({"answer": "no gap", "p_value": 0.0499999999}, "p_value is 0.0499999999, below 5%"),
        ({"memory": 0.20000001}, "memory is 0.20000001, above 0.2"),
        ({"cautious_p_value": 0.05}, "pass values that are not rounded"),
    ],
)
def test_an_answer_that_contradicts_its_row_is_refused(
    changes: dict, message: str, tmp_path: Path
) -> None:
    with pytest.raises(ModelError, match=re.escape(message)) as error:
        write_dashboard(tmp_path / "page.html", **WORDS, results=row(**changes))
    assert "row 2" in str(error.value)
    assert not list(tmp_path.iterdir())


def test_an_answer_about_the_reference_is_refused(tmp_path: Path) -> None:
    results = row().assign(answer=["no gap", "gap"])
    with pytest.raises(ModelError, match=r"row 1 .* the reference"):
        write_dashboard(tmp_path / "page.html", **WORDS, results=results)


def test_a_setting_can_be_named_like_a_test(tmp_path: Path) -> None:
    results = row().drop(columns="answer")
    results.insert(0, "answer", "any word")
    assert said(tmp_path, results) == ("", "not checked")


def test_the_columns_of_an_old_table_are_not_read(tmp_path: Path) -> None:
    """Without an answer, a table that 0.3.0 accepted can use these names for something else."""
    results = row().drop(columns="answer").assign(memory="12 MB", blocks_p_value="none")
    assert said(tmp_path, results) == ("", "not checked")


def test_a_gap_that_has_no_value_is_refused(tmp_path: Path) -> None:
    for results, message in (
        (row(difference=np.inf), "infinite"),
        (row(loss="mse", answer=None).assign(score=[0.0, 1.0]), "MSE of a reference is 0"),
    ):
        with pytest.raises(ModelError, match=message):
            write_dashboard(tmp_path / "page.html", **WORDS, results=results)


def test_every_kind_of_blank_is_a_missing_value(tmp_path: Path) -> None:
    text = row().to_csv(index=False)
    kept = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    for results in (kept, row().convert_dtypes(), row().astype(object).where(row().notna(), None)):
        assert said(tmp_path, results) == ("gain", "gap found: lower loss")


# The published results


def test_the_published_answers_are_kept(tmp_path: Path) -> None:
    results = pd.read_csv(PUBLISHED)
    shown = pd.DataFrame(benchmark(tmp_path, results), index=results.index)
    compared = results["difference"].notna()
    qlike = compared & (results["loss"] == "qlike")
    mse = compared & (results["loss"] == "mse")
    assert (qlike.sum(), mse.sum()) == (900, 900)
    for answer, start in (
        ("gap", "gap found"),
        ("no gap", "no gap found"),
        ("not reliable", "not reliable: "),
    ):
        assert (
            shown["text"][qlike].str.startswith(start) == (results["answer"] == answer)[qlike]
        ).all()
    assert not shown["text"].str.contains("not given", na=False).any()
    assert set(shown["text"][mse]) == {"not checked"}
    assert not shown["tone"][mse].any()
    assert shown["tone"][qlike].value_counts().to_dict() == {"": 742, "loss": 106, "gain": 52}


def test_the_published_results_did_not_change() -> None:
    """The correction is about words and colours: 0.3.0 published these exact bytes."""
    digest = hashlib.sha256(PUBLISHED.read_bytes()).hexdigest()
    assert digest == "cfc1a3426aa0763053348187474b2a7fa3491ebf8b3cd2616a8dd42c90acaa1e"


# The scores of a study


@pytest.fixture(scope="module")
def readme() -> object:
    """The study of the README, where 0.3.0 coloured two gaps that are not reliable."""
    data = load_sample()
    models = [GARCHModel(), HARModel(range_variance(data)), RegimeModel()]
    return walk_forward(models, data.returns, refit_every=63)


def test_the_study_of_the_readme_has_no_colour_with_qlike(readme, tmp_path: Path) -> None:
    table = score_table(readme)
    small = table[(table["loss"] == "qlike") & (table["p_value"] < 0.05)]
    assert len(small) == 2
    assert set(small["answer"]) == {"not reliable"}
    shown = benchmark(tmp_path, None, "study", forecasts=readme)
    assert [each["tone"] for each in shown] == [None, "", "", None, "", ""]
    assert [each["text"] for each in shown][1:3] == ["not reliable: tests disagree"] * 2


def test_new_columns_come_last_and_say_what_compare_says(readme) -> None:
    table = score_table(readme)
    assert list(table) == [*OLD, *NEW]
    assert [
        str(table[name].dtype) for name in ("score", "difference", "p_value", "confidence")
    ] == ["float64"] * 4
    evaluation = readme.evaluate()
    for each in table.itertuples():
        if each.loss == "mse" or each.model == "GARCH(1,1)":
            assert all(pd.isna(getattr(each, name)) for name in NEW)
            continue
        found = evaluation.compare(each.model, "GARCH(1,1)")
        assert (each.p_value, each.cautious_p_value, each.blocks_p_value) == (
            found.usual.p_value,
            found.cautious.p_value,
            found.blocks.p_value,
        )
        assert (each.memory, each.answer) == (found.memory, found.answer)


def test_a_table_gives_the_same_verdicts_after_a_file(readme, tmp_path: Path) -> None:
    table = score_table(readme)
    table.to_csv(tmp_path / "scores.csv", index=False)
    again = pd.read_csv(tmp_path / "scores.csv")
    (tmp_path / "scores.csv").unlink()
    assert benchmark(tmp_path, again) == benchmark(tmp_path, table)


@pytest.mark.parametrize(
    ("size", "horizon", "text"),
    [
        (100, 1, "not tested: too few forecasts"),
        (224, 1, "not tested: too few forecasts"),
        (225, 1, "not reliable: too few forecasts"),
        (999, 1, "not reliable: too few forecasts"),
        (1000, 1, None),
        (419, 21, "not tested: too few forecasts"),
        (421, 21, "not reliable: too few forecasts"),
        (1100, 40, "not tested: too few forecasts"),
    ],
)
def test_a_short_study_says_that_it_is_short(
    size: int, horizon: int, text: str | None, tmp_path: Path
) -> None:
    returns = load_sample().returns.iloc[: 100 + size + horizon - 1]
    models = [EWMA(), HistoricalVolatility()]
    made = walk_forward(models, returns, horizon=horizon, train_size=100, refit_every=5000)
    found = made.evaluate()
    assert len(found.forecasts) == size
    _, model, *_ = benchmark(tmp_path, None, "study", forecasts=made, horizons=(horizon,))
    if text is None:
        assert "few" not in model["text"]
    else:
        assert model["text"].startswith(text)
        assert model["reasons"]
    if text and text.startswith("not tested"):
        with pytest.raises(ModelError, match="too few"):
            found.compare("HistoricalVolatility(21)", "EWMA(0.94)")
    else:
        found.compare("HistoricalVolatility(21)", "EWMA(0.94)")


def test_an_unexpected_error_of_compare_stays_visible(readme, monkeypatch) -> None:
    """Only a lack of forecasts means "not tested". Any other failure must reach the user."""

    def broken(*_: object) -> None:
        raise ModelError("something else")

    monkeypatch.setattr(Evaluation, "compare", broken)
    with pytest.raises(ModelError, match="something else"):
        score_table(readme)


# Words and code


def test_no_threshold_and_no_conclusion_is_left_in_the_page(readme, tmp_path: Path) -> None:
    text = write_dashboard(tmp_path / "page.html", **WORDS, forecasts=readme).read_text("utf-8")
    for words in ("Clearly", "look clear", "forecasts better than", "steady gain", "do the gains"):
        assert words not in text
    code = (ROOT / "src/volatilitylab/dashboard/page.js").read_text(encoding="utf-8")
    assert "data.clear" not in code
    assert not re.search(r"0\.05|5%", code)
    # Only the text of a cell may say "p < 0.001".
    assert not re.search(r"\bp\s*[<>]=?|[<>]=?\s*p\b", re.sub(r'"[^"\n]*"', "", code))


def test_the_documentation_uses_the_words_of_the_page(tmp_path: Path) -> None:
    guide = (ROOT / "docs/dashboard.md").read_text(encoding="utf-8")
    empty = {"answer": "not reliable", **dict.fromkeys(NEW[:3])}
    no = dict.fromkeys(NEW[:2], 0.5) | {"p_value": 0.5, "answer": "no gap"}
    for changes in (
        {},
        {"difference": 0.1},
        no,
        {"answer": None},
        {"answer": "not reliable", "forecasts": 999},
        {"answer": "not reliable", "memory": 0.3},
        {"answer": "not reliable", "blocks_p_value": 0.3},
        {**empty, "forecasts": 200},
        empty,
    ):
        assert f"`{said(tmp_path, row(**changes))[1]}`" in guide
