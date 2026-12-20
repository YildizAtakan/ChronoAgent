import random

import pytest

from chronoagent.data.datetypes import expr_type, is_no_info, is_trivial
from chronoagent.data.records import Record, load_cma, read_jsonl
from chronoagent.data.splits import SplitConfig, allocate, clean, split_museum


@pytest.mark.parametrize(
    "text, expected",
    [
        ("ca. 1830–32", "circa"),
        ("c. 1765", "circa"),
        ("mid- to late 1700s", "century_part"),
        ("late 1st century CE", "century_part"),
        ("1850s–60s", "decade"),
        ("before 1948", "open_ended"),
        ("15th century or later", "open_ended"),
        ("Edo period", "named_period"),
        ("Meiji period", "named_period"),
        ("Meiji 3 (1870)", "regnal_or_calendar"),
        ("dated 985 AH/1576–77 CE", "regnal_or_calendar"),
        ("1735/40", "range"),
        ("dated 1853", "exact"),
        ("74 CE", "exact"),
        ("9–23 CE", "range"),
        ("27 BCE–14 CE", "range"),
        ("300 BCE–600 CE", "range"),
        ("before 1916    this is common era, not BCE", "open_ended"),
        ("?", "other"),
    ],
)
def test_expr_type(text, expected):
    assert expr_type(text) == expected


def test_trivial():
    assert is_trivial("1853") and is_trivial("1853–56")
    assert not is_trivial("ca. 1853")


def test_catalogue_loaders_preserve_integral_years_and_reject_partial_years(tmp_path):
    csv_path = tmp_path / "cma.csv"
    csv_path.write_text("id,creation_date,creation_date_earliest,creation_date_latest,culture,department\n"
                        "1,test,-275.0,1.90e3,,\n2,test,-12.75,15,,\n3,test,Infinity,20,,\n"
                        "4,test,1900.0000000000000000001,1901,,\n")
    assert [(r.object_id, r.begin, r.end) for r in load_cma(csv_path)] == [("1", -275, 1900)]

    path = tmp_path / "memory.jsonl"
    prefix = '{"museum":"cma","object_id":"1","date_text":"test","begin":'
    path.write_text(prefix + '9007199254740993.0,"end":"9007199254740994"}\n')
    row, = read_jsonl(path)
    assert (row.begin, row.end) == (9007199254740993, 9007199254740994)
    for invalid in ("1900.0000000000000000001", "Infinity", "null", "true"):
        path.write_text("\n" + prefix + invalid + ',"end":2000}\n')
        with pytest.raises(ValueError, match="line 2: begin must be a finite integer year"):
            read_jsonl(path)


def test_no_info():
    for s in ["n.d.", "n. d.", "undated", "date unknown", "INVALID", "date uncertain"]:
        assert is_no_info(s), s
    for s in ["undated, 20th century", "n.d. (1930s?)", "c 1875– 1917 (source unknown)", "ca. 1850"]:
        assert not is_no_info(s), s


def _synthetic(museum="m", n=3000, seed=0):
    rng = random.Random(seed)
    forms = ["ca. {y}", "{y}s", "early {c}th century", "before {y}", "{y}–{z}", "dated {y}", "Edo period"]
    recs = []
    for i in range(n):
        y = rng.randint(1000, 1950)
        text = rng.choice(forms).format(y=y, z=y + rng.randint(1, 9), c=y // 100 + 1)
        dept = rng.choice(["A", "B", "C"])
        recs.append(Record(museum, str(i), text, y - 5, y + 5, department=dept))
    # Invalid and trivial records that must be filtered out.
    recs.append(Record(museum, "bad", "ca. 1800", 1900, 1800))
    recs.append(Record(museum, "triv", "1853", 1853, 1853))
    recs.append(Record(museum, "nd", "n.d.", -3200, 1700))
    recs.append(Record(museum, "zero", "ca. 1847 (impression printed 1944)", 0, 0))
    recs.append(recs[0])  # exact duplicate
    return recs


def test_clean_drops_invalid_trivial_and_duplicates():
    kept, dropped = clean(_synthetic())
    assert dropped["begin_after_end"] == 1
    assert dropped["trivial"] >= 1
    assert dropped["duplicate"] >= 1
    assert dropped["no_date_info"] == 1 and dropped["missing_label"] == 1
    assert all(r.begin <= r.end and not is_trivial(r.date_text) for r in kept)
    assert len({r.dedup_key() for r in kept}) == len(kept)


def test_split_has_no_leakage():
    split = split_museum("m", _synthetic(), SplitConfig(n_test=200, n_dev=80, min_per_type=10))
    def norm(rs):
        return {r.date_text.strip().lower() for r in rs}
    test_s, dev_s, mem_s = norm(split.test), norm(split.dev), norm(split.memory)
    assert len(test_s) == len(split.test)  # one record per date string
    assert not test_s & dev_s
    assert not (test_s | dev_s) & mem_s
    assert len(split.test) == 200 and len(split.dev) == 80


def test_split_is_deterministic():
    cfg = SplitConfig(n_test=100, n_dev=40)
    a = split_museum("m", _synthetic(), cfg)
    b = split_museum("m", _synthetic(), cfg)
    assert [r.object_id for r in a.test] == [r.object_id for r in b.test]


def test_allocate_respects_minimum_and_availability():
    alloc = allocate({"a": 1000, "b": 30, "c": 5}, n=100, minimum=15)
    assert alloc["c"] == 5  # cannot exceed what exists
    assert alloc["b"] >= 15
    assert sum(alloc.values()) == 100
    assert allocate({"a": 3}, n=100, minimum=15) == {"a": 3}
    # When minimum * num_types > n, total must still stay capped at n.
    capped = allocate({"a": 20, "b": 20, "c": 20}, n=10, minimum=15)
    assert sum(capped.values()) == 10
    assert allocate({"a": 2, "b": 20, "c": 20}, n=10, minimum=15) == {"a": 2, "b": 4, "c": 4}
    assert allocate({"a": 10}, n=0, minimum=5) == {"a": 0}


def test_benchmark_normalizes_typographic_aliases_but_keeps_meaningful_qualifiers():
    from chronoagent.data.benchmark import expression_key

    assert expression_key("ca. 1853–56") == expression_key("Circa 1853 to 1856")
    assert expression_key("100–50 B.C.E.") == expression_key("100-50 BCE")
    assert expression_key("before 1900") != expression_key("after 1900")
    assert expression_key("ca. 1900") != expression_key("1900")


def test_benchmark_protects_all_held_out_groups_across_museums():
    from chronoagent.data.benchmark import expression_key, split_collections

    collections = {
        museum: [
            Record(museum, str(year), f"{'c.' if museum == 'met' else 'circa'} {year}", year, year)
            for year in range(1900, 1912)
        ]
        for museum in ("met", "cma")
    }
    excluded = {expression_key("ca. 1900")}
    splits = split_collections(
        collections, n_dev=3, n_test=3, seed=4, development_expressions=excluded,
    )
    keys = {
        field: {expression_key(row.date_text) for split in splits.values() for row in getattr(split, field)}
        for field in ("dev", "test", "memory")
    }
    assert not keys["test"] & excluded
    assert not keys["test"] & keys["dev"]
    assert not keys["test"] & keys["memory"]
    assert not keys["dev"] & keys["memory"]
    assert all(len(split.dev) == len(split.test) == 3 for split in splits.values())


def test_single_digit_range_aliases_keep_qualifiers_and_roll_over_decades():
    from chronoagent.data.benchmark import expression_key

    assert expression_key("95.4% probability.") == "95.4% probability"
    assert expression_key("9.54% probability") != expression_key("95.4% probability")
    assert expression_key("c. 1602–3") == expression_key("circa 1602-1603")
    assert expression_key("1899–0") == expression_key("1899–1900")
    assert expression_key("1897–8") != expression_key("ca. 1897–1898")
    assert expression_key("1897–8 BCE") != expression_key("1897–1898 BCE")


@pytest.mark.parametrize(("text", "expected"), [
    ("500 BCE–A.D 300", "range"),
    ("500 B.C. to 300 B.C.", "range"),
    ("A.D. 300–500 BCE", "range"),
    ("ca. 500 BCE–A.D 300", "circa"),
    ("2nd century BCE–1st century CE", "century_part"),
    ("1853", "exact"),
])
def test_reporting_era_ranges(text, expected):
    from chronoagent.evaluation import reported_expr_type

    assert reported_expr_type(text) == expected
    assert expr_type("500 BCE–A.D 300") == "exact"  # Frozen benchmark sampling label.


def test_load_met_and_load_nga_filtering_and_record_serialization(tmp_path):
    from chronoagent.data.records import load_met, load_nga

    met_csv = tmp_path / "met.csv"
    met_csv.write_text(
        "Object ID,Object Date,Object Begin Date,Object End Date,Culture,Period,Dynasty,Reign,Department\n"
        "10,ca. 1760,1755,1765,French,Louis XV,,,Decorative Arts\n"
        "11,,1700,1710,,,,,\n",
        encoding="utf-8",
    )
    met_rows = list(load_met(met_csv))
    assert len(met_rows) == 1 and met_rows[0].object_id == "10" and "culture: French" in met_rows[0].context

    nga_csv = tmp_path / "nga.csv"
    nga_csv.write_text(
        "objectid,displaydate,beginyear,endyear,departmentabbr,accessioned,isvirtual\n"
        "1,1920,1920,1920,PH,1,0\n"
        "2,1921,1921,1921,PH,0,0\n"
        "3,1922,1922,1922,PH,1,1\n",
        encoding="utf-8",
    )
    nga_rows = list(load_nga(nga_csv))
    assert [r.object_id for r in nga_rows] == ["1"]

    with_creator = Record("met", "10", "ca. 1760", 1755, 1765, creator_key="smith")
    assert with_creator.to_dict()["creator_key"] == "smith"
