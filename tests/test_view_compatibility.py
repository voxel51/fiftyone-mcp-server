"""
Compatibility tests for the operator check on view inputs.

Each test builds a view through a tool input and compares it with the
same view built with the FiftyOne Python API.

| Copyright 2017-2026, Voxel51, Inc.
| `voxel51.com <https://voxel51.com/>`_
|
"""

from unittest.mock import MagicMock

import pytest

import fiftyone as fo
import fiftyone.core.stages as fos
from fiftyone import ViewField as F

from fiftyone_mcp.tools.aggregations import (
    compute_bounds,
    count_values,
    distinct,
)
from fiftyone_mcp.tools.expressions import check_view_operators
from fiftyone_mcp.tools.operations import set_view
from fiftyone_mcp.tools.samples import tag_samples, untag_samples
from fiftyone_mcp.tools.utils import _check_stage_classes, _get_view
from fiftyone_mcp.tools.view_builder import _STAGE_BUILDERS, build_view

_DATASET_NAME = "mcp_test_view_compatibility"

_CATEGORIES = ["cat", "dog", "cat", "bird", "dog", "cat", "bird", "dog"]
_SCORES = [0.1, 0.5, 0.3, 0.9, 0.7, 0.4, 0.8, 0.2]
_LABELS = ["cat", "dog", "bird"]
_TAG_COUNTS = {"train": 5, "test": 3}


@pytest.fixture(scope="module")
def dataset():
    """Creates a dataset with scalar, list and label fields."""
    if fo.dataset_exists(_DATASET_NAME):
        fo.delete_dataset(_DATASET_NAME)

    dataset = fo.Dataset(_DATASET_NAME)
    dataset.persistent = True

    samples = []
    for i, (category, score) in enumerate(zip(_CATEGORIES, _SCORES)):
        detections = [
            fo.Detection(
                label=_LABELS[(i + j) % 3],
                confidence=round(0.15 * (j + 1) + 0.05 * i, 2),
                bounding_box=[0.1 * j, 0.1, 0.2, 0.2],
                tags=["hard"] if j == 0 else [],
            )
            for j in range(1 + i % 3)
        ]
        samples.append(
            fo.Sample(
                filepath="image_%d.jpg" % i,
                category=category,
                score=score,
                scores=[score, 1 - score, 0.5],
                names=[category, "zebra", "ant"],
                tags=["train"] if i < 5 else ["test"],
                ground_truth=fo.Detections(detections=detections),
            )
        )

    dataset.add_samples(samples)

    yield dataset

    if fo.dataset_exists(_DATASET_NAME):
        fo.delete_dataset(_DATASET_NAME)


def _ids(view):
    return view.values("id")


def _detections(view):
    return view.values("ground_truth.detections.label")


def _ctx(dataset):
    ctx = MagicMock()
    ctx.dataset = dataset
    return ctx


# Views built with the Python API. None of them should be affected by the
# operator check
_PYTHON_VIEWS = {
    "match_expr": lambda d: d.match(F("score") > 0.45),
    "match_expr_compound": lambda d: d.match(
        (F("score") > 0.2) & (F("category") != "bird")
        | F("tags").contains("test")
    ),
    "match_dict": lambda d: d.match({"score": {"$gt": 0.45}}),
    "match_dict_operators": lambda d: d.match(
        {
            "$or": [
                {"category": {"$in": ["cat", "bird"]}},
                {"score": {"$gte": 0.7}},
            ],
            "tags": {"$exists": True},
        }
    ),
    "match_dict_regex": lambda d: d.match({"category": {"$regex": "^c"}}),
    "match_dict_expr": lambda d: d.match(
        {"$expr": {"$gt": [{"$size": "$ground_truth.detections"}, 1]}}
    ),
    "match_tags": lambda d: d.match_tags("train"),
    "match_labels": lambda d: d.match_labels(
        filter=F("confidence") > 0.3, fields="ground_truth"
    ),
    "filter_labels": lambda d: d.filter_labels(
        "ground_truth", F("label") == "cat"
    ),
    "filter_labels_keep": lambda d: d.filter_labels(
        "ground_truth", F("confidence") > 0.3, only_matches=False
    ),
    "filter_labels_bbox": lambda d: d.filter_labels(
        "ground_truth", F("bounding_box")[2] * F("bounding_box")[3] > 0.01
    ),
    "exists": lambda d: d.exists("ground_truth"),
    "select_fields": lambda d: d.select_fields(["category", "ground_truth"]),
    "exclude_fields": lambda d: d.exclude_fields(["scores"]),
    "sort_by_field": lambda d: d.sort_by("score", reverse=True),
    "sort_by_expr": lambda d: d.sort_by(F("ground_truth.detections").length()),
    "limit_skip": lambda d: d.sort_by("score").skip(2).limit(3),
    "take": lambda d: d.take(3, seed=51),
    "shuffle": lambda d: d.shuffle(seed=51),
    "select_by": lambda d: d.select_by("category", ["cat", "dog"]),
    "select_by_ordered": lambda d: d.select_by(
        "category", ["dog", "cat"], ordered=True
    ),
    "exclude_by": lambda d: d.exclude_by("category", ["bird"]),
    "select_labels": lambda d: d.select_labels(tags="hard"),
    "limit_labels": lambda d: d.limit_labels("ground_truth", 1),
    "map_labels": lambda d: d.map_labels("ground_truth", {"cat": "feline"}),
    "set_field": lambda d: d.set_field(
        "ground_truth.detections",
        F("detections").map(F().set_field("label", F("label").upper())),
    ),
    "set_field_scalar": lambda d: d.set_field("score", F("score") * 2),
    "group_by": lambda d: d.group_by("category"),
    "mongo": lambda d: d.mongo(
        [{"$match": {"score": {"$gt": 0.3}}}, {"$sort": {"score": -1}}]
    ),
    "mongo_group": lambda d: d.mongo(
        [{"$addFields": {"n": {"$size": "$ground_truth.detections"}}}]
    ),
    # These use ``sort()``, which FiftyOne implements with ``$function``
    "sort_array": lambda d: d.match(F("scores").sort()[0] < 0.25),
    "sort_array_reverse": lambda d: d.match(
        F("scores").sort(reverse=True)[0] > 0.75
    ),
    "sort_array_strings": lambda d: d.match(F("names").sort()[0] == "ant"),
    "sort_array_key": lambda d: d.set_field(
        "ground_truth.detections",
        F("detections").sort(key="confidence", numeric=True, reverse=True),
    ),
    "sort_array_key_strings": lambda d: d.set_field(
        "ground_truth.detections", F("detections").sort(key="label")
    ),
    "sort_array_in_filter": lambda d: d.match(
        F("ground_truth.detections")
        .sort(key="confidence", numeric=True)[0]
        .apply(F("confidence"))
        < 0.3
    ),
}


# Views that use the ``Mongo`` stage, which ``view_stages`` does not accept
_NOT_SERIALIZED = {"mongo", "mongo_group"}


class TestPythonViews:
    """Views built with the Python API pass the check unchanged."""

    @pytest.mark.parametrize("name", sorted(_PYTHON_VIEWS))
    def test_supported(self, dataset, name):
        view = _PYTHON_VIEWS[name](dataset)

        check_view_operators(view)

    @pytest.mark.parametrize(
        "name", sorted(set(_PYTHON_VIEWS) - _NOT_SERIALIZED)
    )
    def test_view_stages_round_trip(self, dataset, name):
        expected = _PYTHON_VIEWS[name](dataset)

        view = _get_view(dataset, expected._serialize())

        assert view._pipeline() == expected._pipeline()
        assert _ids(view) == _ids(expected)
        assert _detections(view) == _detections(expected)

    @pytest.mark.parametrize("name", sorted(_NOT_SERIALIZED))
    def test_view_stages_not_serialized(self, dataset, name):
        """``Mongo`` stages are part of the Python API only."""
        expected = _PYTHON_VIEWS[name](dataset)

        with pytest.raises(ValueError, match="Mongo is not supported"):
            _get_view(dataset, expected._serialize())

    def test_every_stage_class_is_serializable(self, dataset):
        """Every stage class other than ``Mongo`` is accepted by name."""
        for name, cls in vars(fos).items():
            if (
                not isinstance(cls, type)
                or not issubclass(cls, fos.ViewStage)
                or cls in (fos.ViewStage, fos.Mongo)
            ):
                continue

            _check_stage_classes(
                [{"_cls": "fiftyone.core.stages." + name, "kwargs": []}]
            )

    def test_view_stages_are_applied(self, dataset):
        """A round trip that fell back to the full dataset would also give
        equal pipelines only if nothing was applied."""
        expected = dataset.match(F("score") > 0.45)

        view = _get_view(dataset, expected._serialize())

        assert len(view) == len(expected) == 4
        assert len(view) < len(dataset)


# Stage specifications and the Python view each one stands for. Every stage
# type the builder supports is listed here or in ``_NOT_COVERED``
_STAGE_SPECS = {
    "Match": (
        [{"type": "Match", "filter": 'F("score") > 0.45'}],
        lambda d: d.match(F("score") > 0.45),
    ),
    "FilterLabels": (
        [
            {
                "type": "FilterLabels",
                "field": "ground_truth",
                "filter": 'F("label") == "cat"',
            }
        ],
        lambda d: d.filter_labels("ground_truth", F("label") == "cat"),
    ),
    "MatchLabels": (
        [
            {
                "type": "MatchLabels",
                "fields": "ground_truth",
                "filter": 'F("confidence") > 0.3',
            }
        ],
        lambda d: d.match_labels(
            filter=F("confidence") > 0.3, fields="ground_truth"
        ),
    ),
    "MatchTags": (
        [{"type": "MatchTags", "tags": ["test"]}],
        lambda d: d.match_tags(["test"]),
    ),
    "FilterField": (
        [
            {
                "type": "FilterField",
                "field": "score",
                "filter": "F() > 0.45",
            }
        ],
        lambda d: d.add_stage(fo.FilterField("score", F() > 0.45)),
    ),
    "SortBy": (
        [{"type": "SortBy", "field_or_expr": "score", "reverse": True}],
        lambda d: d.sort_by("score", reverse=True),
    ),
    "Limit": (
        [
            {"type": "SortBy", "field_or_expr": "score"},
            {"type": "Limit", "limit": 3},
        ],
        lambda d: d.sort_by("score").limit(3),
    ),
    "Skip": (
        [
            {"type": "SortBy", "field_or_expr": "score"},
            {"type": "Skip", "skip": 5},
        ],
        lambda d: d.sort_by("score").skip(5),
    ),
    "Take": (
        [{"type": "Take", "take": 3}],
        None,
    ),
    "Shuffle": (
        [{"type": "Shuffle", "seed": 51}],
        lambda d: d.shuffle(seed=51),
    ),
    "Exists": (
        [{"type": "Exists", "field": "ground_truth"}],
        lambda d: d.exists("ground_truth"),
    ),
    "Select": (
        [{"type": "Select", "sample_ids": "<ids>"}],
        None,
    ),
    "SelectFields": (
        [{"type": "SelectFields", "fields": ["category", "ground_truth"]}],
        lambda d: d.select_fields(["category", "ground_truth"]),
    ),
    "ExcludeFields": (
        [{"type": "ExcludeFields", "fields": ["scores"]}],
        lambda d: d.exclude_fields(["scores"]),
    ),
    "SelectLabels": (
        [{"type": "SelectLabels", "tags": "hard"}],
        lambda d: d.select_labels(tags="hard"),
    ),
    "LimitLabels": (
        [{"type": "LimitLabels", "field": "ground_truth", "limit": 1}],
        lambda d: d.limit_labels("ground_truth", 1),
    ),
    "MapLabels": (
        [
            {
                "type": "MapLabels",
                "field": "ground_truth",
                "map": {"cat": "feline", "dog": "canine"},
            }
        ],
        lambda d: d.map_labels(
            "ground_truth", {"cat": "feline", "dog": "canine"}
        ),
    ),
    "SelectBy": (
        [
            {
                "type": "SelectBy",
                "field": "category",
                "values": ["dog", "cat"],
                "ordered": True,
            }
        ],
        lambda d: d.select_by("category", ["dog", "cat"], ordered=True),
    ),
    "GroupBy": (
        [{"type": "GroupBy", "field_or_expr": "category"}],
        lambda d: d.group_by("category"),
    ),
    "ToPatches": (
        [{"type": "ToPatches", "field": "ground_truth"}],
        None,
    ),
}

# Stage types that need a brain run, an evaluation run or a grouped dataset
_NOT_COVERED = {"SortBySimilarity", "ToEvaluationPatches", "SelectGroupSlices"}


class TestStageSpecs:
    """Stage specifications build the same view as the Python API."""

    def test_every_stage_type_is_listed(self):
        assert set(_STAGE_SPECS) | _NOT_COVERED == set(_STAGE_BUILDERS)

    @pytest.mark.parametrize(
        "name",
        sorted(n for n, (_, python) in _STAGE_SPECS.items() if python),
    )
    def test_matches_python_view(self, dataset, name):
        stages, python = _STAGE_SPECS[name]
        expected = python(dataset)

        view = build_view(dataset, stages)

        assert view._pipeline() == expected._pipeline()
        assert _ids(view) == _ids(expected)
        assert _detections(view) == _detections(expected)

    def test_take(self, dataset):
        view = build_view(dataset, _STAGE_SPECS["Take"][0])

        assert len(view) == 3

    def test_select(self, dataset):
        ids = dataset.match(F("category") == "bird").values("id")

        view = build_view(dataset, [{"type": "Select", "sample_ids": ids}])

        assert sorted(_ids(view)) == sorted(ids)

    def test_to_patches(self, dataset):
        view = build_view(dataset, _STAGE_SPECS["ToPatches"][0])

        assert len(view) == dataset.count("ground_truth.detections")

    @pytest.mark.parametrize(
        "source,python",
        [
            ('F("scores").sort()[0] < 0.25', F("scores").sort()[0] < 0.25),
            (
                'F("scores").sort(reverse=True)[0] > 0.75',
                F("scores").sort(reverse=True)[0] > 0.75,
            ),
            ('F("names").sort()[1] == "cat"', F("names").sort()[1] == "cat"),
            (
                'F("ground_truth.detections")'
                '.sort(key="confidence", numeric=True)[0]'
                '.apply(F("confidence")) < 0.3',
                F("ground_truth.detections")
                .sort(key="confidence", numeric=True)[0]
                .apply(F("confidence"))
                < 0.3,
            ),
            (
                'F("ground_truth.detections").filter(F("label") == "cat")'
                ".length() > 0",
                F("ground_truth.detections")
                .filter(F("label") == "cat")
                .length()
                > 0,
            ),
            (
                'F("category").is_in(["cat", "dog"]) & (F("score") >= 0.3)',
                F("category").is_in(["cat", "dog"]) & (F("score") >= 0.3),
            ),
            (
                'F("category").map_values({"cat": "feline"}) == "feline"',
                F("category").map_values({"cat": "feline"}) == "feline",
            ),
            (
                'F("category").re_match("^c") | F("category").ends_with("d")',
                F("category").re_match("^c") | F("category").ends_with("d"),
            ),
        ],
    )
    def test_expression_strings_run(self, dataset, source, python):
        """Expression strings, including ``sort()``, run on the database
        and select the same samples as the Python expression."""
        expected = dataset.match(python)

        view = build_view(dataset, [{"type": "Match", "filter": source}])

        assert _ids(view) == _ids(expected)
        assert 0 < len(view) < len(dataset)

    def test_chained_stages(self, dataset):
        stages = [
            {"type": "MatchTags", "tags": ["train"]},
            {
                "type": "FilterLabels",
                "field": "ground_truth",
                "filter": 'F("confidence") > 0.2',
            },
            {"type": "SortBy", "field_or_expr": 'F("score") * -1'},
            {"type": "Limit", "limit": 3},
        ]
        expected = (
            dataset.match_tags(["train"])
            .filter_labels("ground_truth", F("confidence") > 0.2)
            .sort_by(F("score") * -1)
            .limit(3)
        )

        view = build_view(dataset, stages)

        assert _ids(view) == _ids(expected)
        assert _detections(view) == _detections(expected)


class TestSetView:
    """``set_view`` convenience inputs select the same samples as before."""

    @pytest.mark.parametrize(
        "match",
        [
            {"category": "cat"},
            {"score": {"$gt": 0.45}},
            {"score": {"$gte": 0.2, "$lt": 0.8}},
            {"category": {"$in": ["cat", "bird"]}},
            {"category": {"$nin": ["cat"]}},
            {"category": {"$ne": "dog"}},
            {"category": {"$regex": "^c", "$options": "i"}},
            {"tags": "train"},
            {"tags": {"$all": ["train"]}},
            {"scores": {"$elemMatch": {"$gt": 0.85}}},
            {"ground_truth.detections.label": "cat"},
            {"ground_truth.detections": {"$size": 2}},
            {"ground_truth.detections.2": {"$exists": True}},
            {"$and": [{"category": "cat"}, {"score": {"$lt": 0.35}}]},
            {"$or": [{"category": "bird"}, {"score": {"$lt": 0.15}}]},
            {"$nor": [{"category": "bird"}]},
            {"$expr": {"$gt": ["$score", 0.45]}},
            {"$expr": {"$gt": [{"$size": "$ground_truth.detections"}, 1]}},
            {"$expr": {"$in": ["$category", ["cat", "dog"]]}},
        ],
    )
    def test_match(self, dataset, match):
        ctx = _ctx(dataset)
        expected = dataset.match(match)

        result = set_view(ctx, match=match)

        assert result["success"] is True
        assert result["data"]["num_samples"] == len(expected)
        assert 0 < len(expected) < len(dataset)
        view = ctx.ops.set_view.call_args.kwargs["view"]
        assert _ids(view) == _ids(expected)

    @pytest.mark.parametrize(
        "filters,expected",
        [
            ({"category": "cat"}, 3),
            ({"category": "dog", "score": 0.5}, 1),
            ({"score": 0.9}, 1),
        ],
    )
    def test_filters(self, dataset, filters, expected):
        ctx = _ctx(dataset)

        result = set_view(ctx, filters=filters)

        assert result["success"] is True
        assert result["data"]["num_samples"] == expected

    def test_combined_inputs(self, dataset):
        ctx = _ctx(dataset)
        expected = (
            dataset.match(F("category") == "cat")
            .match({"score": {"$gt": 0.2}})
            .exists("ground_truth")
            .match_tags("train")
        )

        result = set_view(
            ctx,
            filters={"category": "cat"},
            match={"score": {"$gt": 0.2}},
            exists="ground_truth",
            tags="train",
        )

        assert result["success"] is True
        assert result["data"]["num_samples"] == len(expected) == 1

    def test_sample_ids(self, dataset):
        ctx = _ctx(dataset)
        ids = dataset.match(F("category") == "bird").values("id")

        result = set_view(ctx, sample_ids=ids)

        assert result["success"] is True
        assert result["data"]["num_samples"] == 2

    def test_stages(self, dataset):
        ctx = _ctx(dataset)
        stages = [{"type": "Match", "filter": 'F("scores").sort()[0] < 0.25'}]

        result = set_view(ctx, stages=stages)

        assert result["success"] is True
        assert result["data"]["num_samples"] == len(
            dataset.match(F("scores").sort()[0] < 0.25)
        )

    @pytest.mark.parametrize("name", ["sort_array", "sort_array_key", "mongo"])
    def test_saved_view(self, dataset, name):
        expected = _PYTHON_VIEWS[name](dataset)
        saved = "saved_" + name
        dataset.save_view(saved, expected, overwrite=True)
        ctx = _ctx(dataset)

        try:
            result = set_view(ctx, view_name=saved)
        finally:
            dataset.delete_saved_view(saved)

        assert result["success"] is True
        assert result["data"]["num_samples"] == len(expected)

    @pytest.mark.parametrize(
        "match",
        [
            {"category": "$where"},
            {"category": {"$in": ["$function", "$accumulator"]}},
            {"tags": "$where"},
        ],
    )
    def test_operator_names_as_values(self, dataset, match):
        """An operator name is only checked where it is used as a key."""
        result = set_view(_ctx(dataset), match=match)

        assert result["success"] is True
        assert result["data"]["num_samples"] == 0


class TestToolsWithViewStages:
    """Tools that take ``view_stages`` give the same results as the
    Python API."""

    def _stages(self, dataset, name):
        view = _PYTHON_VIEWS[name](dataset)
        return view, view._serialize()

    @pytest.mark.parametrize(
        "name",
        ["match_expr", "match_dict_operators", "sort_array", "match_tags"],
    )
    def test_count_values(self, dataset, name):
        view, stages = self._stages(dataset, name)

        result = count_values(None, dataset.name, "category", stages)

        assert result["success"] is True
        assert result["data"]["counts"] == view.count_values("category")
        assert result["data"]["total"] == len(view) < len(dataset)

    @pytest.mark.parametrize(
        "name", ["match_expr", "filter_labels", "sort_array"]
    )
    def test_distinct(self, dataset, name):
        view, stages = self._stages(dataset, name)

        result = distinct(
            None, dataset.name, "ground_truth.detections.label", stages
        )

        assert result["success"] is True
        assert result["data"]["values"] == view.distinct(
            "ground_truth.detections.label"
        )

    @pytest.mark.parametrize("name", ["match_tags", "sort_array_reverse"])
    def test_bounds(self, dataset, name):
        view, stages = self._stages(dataset, name)

        result = compute_bounds(None, dataset.name, "score", stages)

        assert result["success"] is True
        assert (result["data"]["min"], result["data"]["max"]) == view.bounds(
            "score"
        )

    def test_no_view_stages(self, dataset):
        result = count_values(None, dataset.name, "category")

        assert result["success"] is True
        assert result["data"]["total"] == len(dataset)

    def test_tag_samples(self, dataset):
        view, stages = self._stages(dataset, "sort_array")
        tag = "compat_tagged"

        try:
            result = tag_samples(None, dataset.name, [tag], view_stages=stages)
            tagged = dataset.match_tags(tag).values("id")
        finally:
            dataset.untag_samples(tag)

        assert result["success"] is True
        assert result["data"]["tagged_count"] == len(view)
        assert sorted(tagged) == sorted(_ids(view))
        assert len(tagged) < len(dataset)

    @pytest.mark.parametrize(
        "stages",
        [
            [{"_cls": "fiftyone.core.stages.NoSuchStage", "kwargs": []}],
            [{"_cls": "fiftyone.core.stages.Limit", "kwargs": [["n", 1]]}, 5],
            [
                {
                    "_cls": "fiftyone.core.stages.Match",
                    "kwargs": [["no_such_argument", 1]],
                }
            ],
            [
                {
                    "_cls": "fiftyone.core.stages.SelectFields",
                    "kwargs": [["field_names", ["no_such_field"]]],
                }
            ],
            {"_cls": "fiftyone.core.stages.Limit", "kwargs": [["n", 1]]},
        ],
    )
    def test_view_stages_that_cannot_be_applied(self, dataset, stages):
        """Stages that cannot be applied give an error, not the results
        for the whole dataset."""
        tag = "compat_not_tagged"

        try:
            tagged = tag_samples(None, dataset.name, [tag], view_stages=stages)
            untagged = untag_samples(
                None, dataset.name, ["train"], view_stages=stages
            )
            counts = count_values(None, dataset.name, "category", stages)
            assert dataset.count_sample_tags().get(tag, 0) == 0
            assert dataset.count_sample_tags() == _TAG_COUNTS
        finally:
            dataset.untag_samples(tag)

        for result in (tagged, untagged, counts):
            assert result["success"] is False
            assert "Invalid view_stages" in result["error"]
