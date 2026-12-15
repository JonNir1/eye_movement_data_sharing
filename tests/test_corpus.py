"""Unit tests for how the analytic sample is built from the Godwin corpus, on a stubbed corpus.

They check the rules (which records are excluded, how an article is classified), not the counts the manuscript
reports: those depend on the frozen snapshot, and are recorded in CLAUDE.md under "Sample construction".
"""

import pandas as pd
import pytest

from helpers import dataset
from prepare_data import _assign_eyemovement_sharing_class

_ELIGIBLE = {
    "IS_PRIMARY_RESEARCH_HUMAN": "YES", "IS_VISUAL_SEARCH": "YES", "IS_EYE_TRACKING": "YES",
    "YEAR_PUBLISHED": 2020, "IsRetracted": False,
}


class TestAnalyticSample:
    def test_each_exclusion_criterion_removes_only_its_own_records(self, monkeypatch):
        records = {
            "first year": {"DOI": "10.1/a", "YEAR_PUBLISHED": 2017},
            "last year": {"DOI": "10.1/b", "YEAR_PUBLISHED": 2022},
            "before range": {"DOI": "10.1/c", "YEAR_PUBLISHED": 2016},
            "after range": {"DOI": "10.1/d", "YEAR_PUBLISHED": 2023},
            "not human": {"DOI": "10.1/e", "IS_PRIMARY_RESEARCH_HUMAN": "NO"},
            "not visual search": {"DOI": "10.1/f", "IS_VISUAL_SEARCH": "NO"},
            "not eye tracking": {"DOI": "10.1/g", "IS_EYE_TRACKING": "NO"},
            "failed lookup": {"DOI": None, "IsRetracted": None},
            "retracted": {"DOI": "10.1/h", "IsRetracted": True},
            "duplicate": {"DOI": "10.1/a"},
            # an excluded copy must not take its eligible sibling down with it
            "sibling of excluded": {"DOI": "10.1/e"},
        }
        merged = pd.DataFrame.from_dict({name: {**_ELIGIBLE, **record} for name, record in records.items()}, orient="index")
        monkeypatch.setattr(dataset, "build_merged", lambda: merged)

        sample = dataset.build_analytic_sample(verbose=False)
        assert list(sample.index) == ["first year", "last year", "sibling of excluded"]


class TestSharingGranularityRule:
    """Multi-level sharers are classified at the finest granularity, so groups never double-count."""

    @pytest.mark.parametrize(
        "flags, expected",
        [
            ({"BY_FIXATION": "NO", "BY_TRIAL": "NO", "BY_PPT": "NO"}, "NONE"),
            ({"BY_FIXATION": "NO", "BY_TRIAL": "NO", "BY_PPT": "YES"}, "PARTICIPANT"),
            # finest wins whenever more than one level is shared
            ({"BY_FIXATION": "NO", "BY_TRIAL": "YES", "BY_PPT": "YES"}, "TRIAL"),
            ({"BY_FIXATION": "YES", "BY_TRIAL": "YES", "BY_PPT": "YES"}, "FIXATION"),
        ],
    )
    def test_finest_granularity_wins(self, flags, expected):
        assigned = _assign_eyemovement_sharing_class(pd.DataFrame([flags]))
        assert assigned.iloc[0] == expected
