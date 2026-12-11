"""
Tests for the view builder.

| Copyright 2017-2026, Voxel51, Inc.
| `voxel51.com <https://voxel51.com/>`_
|
"""

from unittest.mock import MagicMock

import pytest

import fiftyone as fo
from fiftyone import ViewExpression
from fiftyone import ViewField as F

from fiftyone_mcp.tools.expressions import (
    check_operators,
    check_view_operators,
)
from fiftyone_mcp.tools.operations import set_view
from fiftyone_mcp.tools.utils import _get_view
from fiftyone_mcp.tools.view_builder import (
    build_view,
    _eval_expr,
    _resolve_field_or_expr,
)


@pytest.fixture
def test_dataset():
    """Creates a test dataset with various fields."""
    dataset_name = "mcp_test_view_builder"

    if fo.dataset_exists(dataset_name):
        fo.delete_dataset(dataset_name)

    dataset = fo.Dataset(dataset_name)
    dataset.persistent = True
    dataset.add_sample_field("score", fo.FloatField)
    dataset.add_sample_field("category", fo.StringField)

    samples = []
    categories = [
        "cat", "dog", "cat", "bird", "dog",
        "cat", "bird", "dog", "cat", "bird",
    ]
    scores = [0.1, 0.5, 0.3, 0.9, 0.7, 0.4, 0.8, 0.2, 0.6, 0.95]

    for i, (cat, score) in enumerate(
        zip(categories, scores)
    ):
        samples.append(
            fo.Sample(
                filepath="image_%d.jpg" % i,
                category=cat,
                score=score,
                tags=["train"] if i < 7 else ["test"],
            )
        )

    dataset.add_samples(samples)

    yield dataset

    if fo.dataset_exists(dataset_name):
        fo.delete_dataset(dataset_name)


class TestEvalExpr:
    """Tests for _eval_expr."""

    def test_simple_comparison(self):
        """Test a simple F() comparison."""
        expr = _eval_expr('F("score") > 0.5')
        assert expr is not None

    def test_equality(self):
        """Test F() equality expression."""
        expr = _eval_expr('F("category") == "cat"')
        assert expr is not None

    def test_backtick_stripping(self):
        """Test that backticks are stripped."""
        expr = _eval_expr('`F("score") > 0.5`')
        assert expr is not None

    def test_invalid_expression(self):
        """Test that invalid expressions raise ValueError."""
        with pytest.raises(ValueError, match="Invalid F"):
            _eval_expr("not_valid_python(")

    def test_non_string_raises(self):
        """Test that non-string input raises ValueError."""
        with pytest.raises(ValueError, match="Expected"):
            _eval_expr(42)

    def test_no_builtins_available(self):
        """Test that builtins are not accessible."""
        with pytest.raises(ValueError):
            _eval_expr("__import__('os')")

    @pytest.mark.parametrize(
        "source, expected",
        [
            ('F("score") > 0.5', F("score") > 0.5),
            ('F("score") >= -1', F("score") >= -1),
            (
                '(F("category") == "cat") & (F("score") > 0.5)',
                (F("category") == "cat") & (F("score") > 0.5),
            ),
            (
                '(F("category") == "cat") | ~(F("score") < 0.5)',
                (F("category") == "cat") | ~(F("score") < 0.5),
            ),
            (
                'F("category").is_in(["cat", "dog"])',
                F("category").is_in(["cat", "dog"]),
            ),
            (
                'F("detections").filter(F("label") == "cat").length() > 0',
                F("detections").filter(F("label") == "cat").length() > 0,
            ),
            (
                'F("bounding_box")[2] * F("bounding_box")[3] > 0.25',
                F("bounding_box")[2] * F("bounding_box")[3] > 0.25,
            ),
            ('F("tags")[1:3].length() == 2', F("tags")[1:3].length() == 2),
            (
                'F("filepath").ends_with(".jpg", case_sensitive=False)',
                F("filepath").ends_with(".jpg", case_sensitive=False),
            ),
            (
                'F("metadata.size_bytes") > 1024 * 1024',
                F("metadata.size_bytes") > 1024 * 1024,
            ),
            ("F() > 0.5", F() > 0.5),
            (
                'F("detections").sort(key="confidence", numeric=True)',
                F("detections").sort(key="confidence", numeric=True),
            ),
            (
                'F("detections").sort("bounding_box.area", reverse=True)',
                F("detections").sort("bounding_box.area", reverse=True),
            ),
            ('F("tags").sort()', F("tags").sort()),
            ('F("tags").sort(numeric=True)', F("tags").sort(numeric=True)),
            (
                'F("a").set_field("label", "cat")',
                F("a").set_field("label", "cat"),
            ),
            (
                'F("a").set_field("meta.label", F("b"))',
                F("a").set_field("meta.label", F("b")),
            ),
            (
                'F("label").map_values({"cat": "feline", "dog": "canine"})',
                F("label").map_values({"cat": "feline", "dog": "canine"}),
            ),
            ('F("a") == F("b").to_mongo()', F("a") == F("b").to_mongo()),
            (
                'F.any([F("a") > 1, F("b") < 2])',
                F.any([F("a") > 1, F("b") < 2]),
            ),
        ],
    )
    def test_matches_python_expression(self, source, expected):
        """Test that parsed strings match the Python-built expression."""
        expr = _eval_expr(source)
        assert isinstance(expr, ViewExpression)
        assert expr.to_mongo() == expected.to_mongo()

    @pytest.mark.parametrize(
        "source",
        [
            "score > 0.5",
            "F",
            'F("score").label',
            'F("score")._expr',
            'F("score").to_mongo().keys()',
            '"a".upper()',
            "lambda: 1",
            "[x for x in (1, 2)]",
            'f"{F}"',
            'F("a") if True else F("b")',
            'F(*["a"])',
            'not F("a")',
            'F("a") and F("b")',
            'F("a") in ["x"]',
            '0 < F("a") < 1',
            'F("a") == b"x"',
            "9 ** 9 ** 9",
            '"abc"[0]',
            'F("a").sort(key="not a field")',
            'F("a").sort("not a field")',
            'F("a").sort(key="")',
            'F("a").sort(key=".b")',
            'F("a").sort(key=1)',
            'F("a").sort(key=F("b"))',
            'F.from_ast({"t": "field", "path": "a"})',
            'F("a").set_field("not a field", 1)',
            'F("a").set_field("$x", 1)',
            'F("a").set_field(1, 1)',
            'F("a") == {"$gt": 1}',
            'F("a").is_in([{"$literal": "x"}])',
            'F("a").if_else({"x": {"$add": [1, 2]}}, 1)',
            "1",
            '"label"',
            "",
            'F("a"); F("b")',
        ],
    )
    def test_unsupported_syntax(self, source):
        """Test that syntax outside the F() grammar raises ValueError."""
        with pytest.raises(ValueError):
            _eval_expr(source)

    def test_too_long(self):
        """Test that oversized expressions raise ValueError."""
        with pytest.raises(ValueError, match="too long"):
            _eval_expr('F("a") == "%s"' % ("x" * 10000))


class TestResolveFieldOrExpr:
    """Tests for _resolve_field_or_expr."""

    def test_plain_field_name(self):
        """Test that plain strings are returned as-is."""
        assert _resolve_field_or_expr("score") == "score"

    def test_f_expression(self):
        """Test that F() strings are evaluated."""
        result = _resolve_field_or_expr('F("score")')
        assert result is not None
        assert not isinstance(result, str)

    def test_nested_field(self):
        """Test nested field path."""
        assert _resolve_field_or_expr(
            "predictions.label"
        ) == "predictions.label"


class TestBuildView:
    """Tests for build_view."""

    def test_empty_stages(self, test_dataset):
        """Test that empty stages returns full dataset view."""
        view = build_view(test_dataset, [])
        assert len(view) == len(test_dataset)

    def test_match_stage(self, test_dataset):
        """Test Match stage with F() expression."""
        view = build_view(
            test_dataset,
            [
                {
                    "type": "Match",
                    "filter": 'F("category") == "cat"',
                },
            ],
        )
        assert len(view) == 4
        for sample in view:
            assert sample.category == "cat"

    def test_limit_stage(self, test_dataset):
        """Test Limit stage."""
        view = build_view(
            test_dataset,
            [{"type": "Limit", "limit": 3}],
        )
        assert len(view) == 3

    def test_skip_stage(self, test_dataset):
        """Test Skip stage."""
        view = build_view(
            test_dataset,
            [{"type": "Skip", "skip": 5}],
        )
        assert len(view) == 5

    def test_sort_by_stage(self, test_dataset):
        """Test SortBy stage."""
        view = build_view(
            test_dataset,
            [
                {
                    "type": "SortBy",
                    "field_or_expr": "score",
                    "reverse": True,
                },
            ],
        )
        scores = view.values("score")
        assert scores == sorted(scores, reverse=True)

    def test_exists_stage(self, test_dataset):
        """Test Exists stage."""
        view = build_view(
            test_dataset,
            [{"type": "Exists", "field": "score"}],
        )
        assert len(view) == 10

    def test_match_tags_stage(self, test_dataset):
        """Test MatchTags stage."""
        view = build_view(
            test_dataset,
            [{"type": "MatchTags", "tags": ["test"]}],
        )
        assert len(view) == 3

    def test_select_fields_stage(self, test_dataset):
        """Test SelectFields stage."""
        view = build_view(
            test_dataset,
            [
                {
                    "type": "SelectFields",
                    "fields": ["category", "score"],
                },
            ],
        )
        assert len(view) == 10

    def test_chained_stages(self, test_dataset):
        """Test multiple stages chained together."""
        view = build_view(
            test_dataset,
            [
                {
                    "type": "Match",
                    "filter": 'F("score") > 0.5',
                },
                {
                    "type": "SortBy",
                    "field_or_expr": "score",
                    "reverse": True,
                },
                {"type": "Limit", "limit": 2},
            ],
        )
        assert len(view) == 2
        scores = view.values("score")
        assert all(s > 0.5 for s in scores)
        assert scores == sorted(scores, reverse=True)

    def test_unknown_stage_type(self, test_dataset):
        """Test that unknown stage type raises ValueError."""
        with pytest.raises(ValueError, match="unknown type"):
            build_view(
                test_dataset,
                [{"type": "NonexistentStage"}],
            )

    def test_invalid_stage_params(self, test_dataset):
        """Test that invalid params raise ValueError."""
        with pytest.raises(ValueError):
            build_view(
                test_dataset,
                [
                    {
                        "type": "Match",
                        "filter": "invalid(",
                    },
                ],
            )

    def test_take_stage(self, test_dataset):
        """Test Take stage."""
        view = build_view(
            test_dataset,
            [{"type": "Take", "take": 5}],
        )
        assert len(view) == 5

    def test_shuffle_stage(self, test_dataset):
        """Test Shuffle stage with seed."""
        view = build_view(
            test_dataset,
            [{"type": "Shuffle", "seed": 42}],
        )
        assert len(view) == 10

    def test_exclude_fields_stage(self, test_dataset):
        """Test ExcludeFields stage."""
        view = build_view(
            test_dataset,
            [
                {
                    "type": "ExcludeFields",
                    "fields": ["score"],
                },
            ],
        )
        assert len(view) == 10

    def test_sort_by_f_expression(self, test_dataset):
        """Test SortBy with F() expression."""
        view = build_view(
            test_dataset,
            [
                {
                    "type": "SortBy",
                    "field_or_expr": 'F("score")',
                    "reverse": False,
                },
            ],
        )
        scores = view.values("score")
        assert scores == sorted(scores)


_FUNCTION = {"body": "function() { return true; }", "args": [], "lang": "js"}

_SORT_FUNCTION = {
    "body": "function(array) { array.sort((a, b) => a - b); return array; }",
    "args": ["$scores"],
    "lang": "js",
}


class TestCheckOperators:
    """Tests for the operators accepted in view inputs."""

    @pytest.mark.parametrize(
        "value",
        [
            {"category": "cat"},
            {"score": {"$gt": 0.5}},
            {"$expr": {"$gt": ["$score", 0.5]}},
            {"$and": [{"category": "cat"}, {"score": {"$lt": 1}}]},
            [{"type": "Match", "filter": 'F("score") > 0.5'}],
            [{"type": "MapLabels", "field": "gt", "map": {"cat": "feline"}}],
            {"$expr": {"$function": _SORT_FUNCTION}},
            None,
            "category",
        ],
    )
    def test_supported(self, value):
        check_operators(value, "match")

    @pytest.mark.parametrize(
        "value",
        [
            {"$where": "true"},
            {"$and": [{"category": "cat"}, {"$where": "true"}]},
            {"$expr": {"$function": _FUNCTION}},
            {"$expr": {"$eq": [{"$function": _FUNCTION}, True]}},
            {"category": {"$function": _FUNCTION}},
            {"$function": dict(_SORT_FUNCTION, extra=1)},
            {"$function": "function() {}"},
            [{"$group": {"_id": None, "n": {"$accumulator": {}}}}],
            [{"type": "SortBy", "field_or_expr": {"$function": _FUNCTION}}],
            [{"type": "SelectBy", "field": "a", "values": [{"$where": "1"}]}],
            [
                {
                    "_cls": "fiftyone.core.stages.Mongo",
                    "kwargs": [["pipeline", [{"$match": {"$where": "true"}}]]],
                }
            ],
            ({"$where": "true"},),
        ],
    )
    def test_unsupported(self, value):
        with pytest.raises(ValueError, match="is not supported"):
            check_operators(value, "match")

    def test_error_names_input_and_operator(self):
        with pytest.raises(ValueError, match=r"Invalid match: \$where"):
            check_operators({"$where": "true"}, "match")


class TestViewOperators:
    """Tests that views are built only from supported operators."""

    def test_stage_spec(self, test_dataset):
        stages = [
            {"type": "SortBy", "field_or_expr": {"$function": _FUNCTION}}
        ]
        with pytest.raises(ValueError, match="is not supported"):
            build_view(test_dataset, stages)

    def test_built_view(self, test_dataset):
        view = test_dataset.mongo([{"$match": {"$where": "true"}}])
        with pytest.raises(ValueError, match=r"Invalid view: \$where"):
            check_view_operators(view)

    def test_built_view_supported(self, test_dataset):
        view = test_dataset.match(F("score") > 0.5).sort_by("score")
        check_view_operators(view)

    def test_view_stages(self, test_dataset):
        stage = fo.Mongo([{"$match": {"$where": "true"}}])
        with pytest.raises(ValueError, match="Invalid view_stages"):
            _get_view(test_dataset, [stage._serialize()])

    @pytest.mark.parametrize(
        "cls_name",
        [
            "fiftyone.core.stages.Mongo",
            "fiftyone.core.stages.ViewStage",
            "fiftyone.core.stages.ViewStageError",
            "fiftyone.core.stages.etau",
            "fiftyone.core.stages.NoSuchStage",
            "fiftyone.core.dataset.Dataset",
            "collections.OrderedDict",
            "Match",
            "",
            None,
            5,
        ],
    )
    def test_view_stages_class(self, test_dataset, cls_name):
        stages = [{"_cls": cls_name, "kwargs": []}]
        with pytest.raises(ValueError, match="Invalid view_stages"):
            _get_view(test_dataset, stages)

    def test_view_stages_class_is_not_imported(self, test_dataset):
        import sys

        name = "tests.view_stage_module_that_is_never_imported"
        stages = [{"_cls": name + ".Stage", "kwargs": []}]
        with pytest.raises(ValueError, match="Invalid view_stages"):
            _get_view(test_dataset, stages)

        assert name not in sys.modules

    def test_view_stages_serialized_mongo(self, test_dataset):
        stage = fo.Mongo([{"$match": {"score": {"$gt": 0.5}}}])
        with pytest.raises(ValueError, match="Mongo is not supported"):
            _get_view(test_dataset, [stage._serialize()])

    @pytest.mark.parametrize(
        "stages",
        [
            [{"_cls": "fiftyone.core.stages.Match", "kwargs": [["x", 1]]}],
            [{"_cls": "fiftyone.core.stages.Limit"}],
            ["fiftyone.core.stages.Limit"],
            {"_cls": "fiftyone.core.stages.Limit", "kwargs": [["n", 1]]},
        ],
    )
    def test_view_stages_not_applied(self, test_dataset, stages):
        with pytest.raises(ValueError, match="Invalid view_stages"):
            _get_view(test_dataset, stages)

    def test_view_stages_supported(self, test_dataset):
        stage = fo.Match(F("score") > 0.5)
        view = _get_view(test_dataset, [stage._serialize()])
        assert len(view) == 5

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"match": {"$where": "true"}},
            {"match": {"$expr": {"$function": _FUNCTION}}},
            {"filters": {"category": {"$function": _FUNCTION}}},
        ],
    )
    def test_set_view(self, test_dataset, kwargs):
        ctx = MagicMock()
        ctx.dataset = test_dataset

        result = set_view(ctx, **kwargs)

        assert result["success"] is False
        assert "is not supported" in result["error"]
        ctx.ops.set_view.assert_not_called()

    def test_set_view_supported(self, test_dataset):
        ctx = MagicMock()
        ctx.dataset = test_dataset

        result = set_view(
            ctx, match={"score": {"$gt": 0.5}}, filters={"category": "cat"}
        )

        assert result["success"] is True
        assert result["data"]["num_samples"] == 1

    def test_set_view_saved_view(self, test_dataset):
        view = test_dataset.mongo([{"$match": {"$where": "true"}}])
        test_dataset.save_view("saved", view)

        ctx = MagicMock()
        ctx.dataset = test_dataset

        result = set_view(ctx, view_name="saved")

        assert result["success"] is False
        ctx.ops.set_view.assert_not_called()
