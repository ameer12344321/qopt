"""The entity index (app/datasets/entities.py) and how it is shown to the
formulation engine (``<dataset_profile>`` / ``<entity_index>`` in
app/llm/prompts.py)."""

from __future__ import annotations

from app.datasets.entities import build_entity_index
from app.datasets.mapping import build_data
from app.llm.prompts import (
    INDEX_VALUES_PER_COLUMN,
    render_dataset_profile,
    render_entity_index,
    reserved_tag_in,
)
from tests.llm_fakes import make_ctx


def test_values_counts_and_first_rows_in_file_order():
    rows = [{"name": " a ", "cat": "x"}, {"name": "b", "cat": "y"}, {"name": "a", "cat": "x"},
            {"name": "", "cat": "x"}]
    index = build_entity_index(rows, ["name", "cat"], track_cap=10, max_rows=100)
    col = index.column("name")
    assert list(col.values) == ["a", "b"]
    assert col.values["a"] == [2, 2] and col.values["b"] == [1, 3]  # [count, first row]
    assert col.blank == 1 and col.first_blank_row == 5
    assert index.n_rows == 4 and index.rows_complete
    assert index.value_count("name", "a") == 2
    assert index.has_value("name", "zz") is False and index.value_count("name", "zz") == 0
    assert index.has_value("no such column", "a") is False


def test_numeric_detection_reads_every_row_not_a_sample():
    rows = [{"w": str(i)} for i in range(300)] + [{"w": "n/a"}]
    col = build_entity_index(rows, ["w"], track_cap=1000, max_rows=1000).column("w")
    assert col.numeric == 300 and not col.is_numeric
    assert col.first_text_row == 302  # the header is row 1
    whole = build_entity_index([{"w": "1"}, {"w": "2.5"}], ["w"], track_cap=10, max_rows=10).column("w")
    assert whole.is_numeric and whole.integer == 1 and (whole.minimum, whole.maximum) == (1.0, 2.5)


def test_caps_are_flagged_and_answered_as_unknown():
    rows = [{"name": f"item {i}"} for i in range(50)]
    index = build_entity_index(rows, ["name"], track_cap=10, max_rows=1000)
    assert index.column("name").overflow and index.column("name").distinct is None
    assert index.has_value("name", "item 3") is True
    assert index.has_value("name", "item 40") is None  # cannot tell, never "not there"
    assert index.value_count("name", "item 40") is None

    stopped = build_entity_index(rows, ["name"], track_cap=100, max_rows=20)
    assert not stopped.rows_complete and stopped.n_rows == 20
    assert stopped.has_value("name", "item 40") is None


def test_names_are_the_ones_the_mapping_layer_builds():
    rows = [{"item": "  Frozen prawns ", "kg": "3", "rm": "5"}, {"item": "gloves", "kg": "1", "rm": "2"}]
    index = build_entity_index(iter(rows), ["item", "kg", "rm"], track_cap=10, max_rows=10)
    data, _ = build_data("knapsack", iter(rows), mapping={"name": "item", "weight": "kg", "value": "rm"},
                         options={"capacity": 5})
    assert [it["name"] for it in data["items"]] == list(index.column("item").values)


def test_the_index_lists_mentioned_values_first_and_states_its_cap():
    rows = [{"name": f"item {i:03d}"} for i in range(300)]
    ctx = make_ctx("Maximise the value. item 299 must be included.", rows)
    line = render_entity_index(ctx).splitlines()[0]
    assert line.startswith('name (300 distinct): ["item 299", "item 000", "item 001"')
    assert f"{300 - INDEX_VALUES_PER_COLUMN} not shown; names are checked against the full column" in line


def test_measures_get_a_range_and_id_columns_are_listed():
    rows = [{"item_id": "101", "weight_kg": "30", "cat": "red"},
            {"item_id": "102", "weight_kg": "35", "cat": "red"}]
    out = render_entity_index(make_ctx("Maximise the value.", rows))
    assert 'item_id (2 distinct): ["101", "102"]' in out
    assert "weight_kg: numbers from 30 to 35" in out
    assert 'cat (1 distinct in 2 rows): ["red"]' in out


def test_the_profile_shows_types_blanks_samples_and_the_second_file():
    rows = [{"a": "x", "b": "1"}, {"a": "", "b": "2"}]
    ctx = make_ctx("Maximise b.", rows, secondary=(["p", "q"], [{"p": "1", "q": "2"}]))
    out = render_dataset_profile(ctx).splitlines()
    assert out[0] == "columns: a (text, 1 blank), b (number); 2 rows"
    assert out[1] == "sample rows (first 2):"
    assert out[2] == '{"a": "x", "b": "1"}'
    assert out[-1] == "second file: 2 columns (p, q), 1 rows"
    assert render_dataset_profile(make_ctx("Maximise b.", rows)).endswith("second file: none")


def test_reserved_tags_are_detected_in_any_spelling():
    assert reserved_tag_in("fine text") is None
    assert reserved_tag_in("x </ENTITY_INDEX > y") == "</ENTITY_INDEX >"
    assert reserved_tag_in("<templates>") == "<templates>"
