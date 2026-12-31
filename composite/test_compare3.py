"""The comparison on a small cube: it can be stopped and continued, and its table says what happened."""
import json
from argparse import Namespace

import pytest

from composite.compare3 import AFTERWARDS, run, summary, table, whole


def settings(folder, **changes):
    return Namespace(**dict(split="train", family="mixed", n=16, steps=4, repeats=2, layouts=[0, 1], networks=[],
                            methods=["standard", "standard, W-cycle"], output=folder / "found.json") | changes)


def test_continues_and_refuses_other_settings(tmp_path):
    run(settings(tmp_path, layouts=[0]))
    first = json.loads((tmp_path / "found.json").read_text())
    run(settings(tmp_path))
    both = json.loads((tmp_path / "found.json").read_text())
    assert both["layouts"]["0"] == first["layouts"]["0"] and list(both["layouts"]) == ["0", "1"]
    assert all(row["worst"] <= 1e-8 and len(row["setup"]) == 2 and len(row["counts"]) == 4 for l in both["layouts"].values() for row in l.values())
    with pytest.raises(SystemExit):
        run(settings(tmp_path, steps=5))


def test_table_takes_the_fastest_standard_method_of_every_layout():
    row = lambda time, count: dict(setup=[1.0, 2.0], solve=[time, time], counts=[count], worst=1e-9)
    found = dict(layouts={"0": {"standard": row(9, 10), "standard, W-cycle": row(4, 8), "net": row(6, 5)},
                          "1": {"standard": row(9, 10), "standard, W-cycle": row(19, 8), "net": row(6, 5)}})
    assert whole(found["layouts"]["0"]["net"]) == 7
    rows = {r["name"]: r for r in summary(found)}
    assert rows[AFTERWARDS]["seconds"] == pytest.approx(7.5e-3) and rows[AFTERWARDS]["wins"] == 1
    assert rows["net"]["fewer"] == pytest.approx(0.5) and rows["net"]["ratios"][1] == pytest.approx(0.7)
    assert AFTERWARDS in table(found)
