"""Unit tests for `helpers.dataset.citations_since_publication`,
`helpers.dataset.citations_through_shared_year`, `helpers.dataset.weeks_through_shared_year`,
and `helpers.dataset.fwci_with_zeros_imputed`.

These build small frames by hand rather than loading the corpus: the real data lives in the
gitignored `data_store/`, and a unit test should not depend on it being present.
"""

import numpy as np
import pandas as pd
import pytest

from helpers import dataset
from helpers.config import VENUE_IMPACT_METRIC
from helpers.dataset import (
    build_citations_frame, build_feature_matrix, citations_since_publication,
    citations_through_shared_year, fwci_with_zeros_imputed, to_smf_columns,
    weeks_through_shared_year,
)


def make_articles(
        rows: dict,
        years: range = range(2017, 2021),
        last_update: dict = None,
        total_citations: dict = None,
        publication_date: dict = None,
) -> pd.DataFrame:
    """Build an articles frame from {article_id: (publication_year, {calendar_year: count})}.

    `last_update`, `total_citations`, and `publication_date` are optional {article_id: value}
    maps, only needed by tests for `citations_through_shared_year` / `weeks_through_shared_year`.
    """
    index = pd.Index(list(rows), name="article")
    data = {"PublicationYear": [rows[a][0] for a in rows]}
    for year in years:
        data[f"Citations{year}"] = [rows[a][1].get(year, np.nan) for a in rows]
    if last_update is not None:
        data["LastUpdate"] = pd.to_datetime([last_update[a] for a in rows], utc=True)
    if total_citations is not None:
        data["TotalCitations"] = [total_citations[a] for a in rows]
    if publication_date is not None:
        data["PublicationDate"] = pd.to_datetime([publication_date[a] for a in rows], utc=True)
    return pd.DataFrame(data, index=index)


class TestOffsets:
    def test_publication_year_becomes_year_0(self):
        articles = make_articles({"a": (2018, {2018: 5, 2019: 7})})
        result = citations_since_publication(articles)
        assert result.loc["a", "year_0"] == 5
        assert result.loc["a", "year_1"] == 7

    def test_articles_from_different_cohorts_align_on_offset(self):
        articles = make_articles({
            "old": (2017, {2017: 1, 2018: 2}),
            "new": (2019, {2019: 1, 2020: 2}),
        })
        result = citations_since_publication(articles)
        assert result.loc["old", "year_0"] == result.loc["new", "year_0"] == 1
        assert result.loc["old", "year_1"] == result.loc["new", "year_1"] == 2

    def test_pre_publication_citations_are_dropped(self):
        # a citation dated before the article existed has no meaningful offset
        articles = make_articles({"a": (2019, {2017: 3, 2019: 4})})
        result = citations_since_publication(articles)
        assert result.loc["a", "year_0"] == 4
        assert result.loc["a"].sum() == 4  # the stray 3 is gone, not folded into year_0

    def test_columns_are_ordered_numerically_not_lexicographically(self):
        # year_10 must come after year_9, which string sorting would get wrong
        articles = make_articles({"a": (2010, {y: 1 for y in range(2010, 2022)})},
                                 years=range(2010, 2022))
        result = citations_since_publication(articles)
        offsets = [int(c.removeprefix("year_")) for c in result.columns]
        assert offsets == sorted(offsets)
        assert result.columns[-1] == "year_11"


class TestMissingData:
    def test_missing_cell_within_range_reads_as_zero(self):
        # OpenAlex omits years with no citations, so a gap means zero
        articles = make_articles({"a": (2017, {2017: 2, 2019: 1})})
        result = citations_since_publication(articles)
        assert result.loc["a", "year_1"] == 0

    def test_offset_beyond_calendar_range_stays_nan(self):
        # 2020 is the last calendar column, so a 2019 article has no year_2 to report
        articles = make_articles({"early": (2017, {}), "late": (2019, {})})
        result = citations_since_publication(articles)
        assert result.loc["early", "year_3"] == 0        # observed, simply uncited
        assert pd.isna(result.loc["late", "year_3"])     # not yet observed
        assert not pd.isna(result.loc["late", "year_1"])


class TestFrameContract:
    def test_index_is_preserved_in_order_and_name(self):
        articles = make_articles({"c": (2017, {}), "a": (2018, {}), "b": (2019, {})})
        result = citations_since_publication(articles)
        assert list(result.index) == ["c", "a", "b"]
        assert result.index.name == "article"


    def test_input_is_not_mutated(self):
        articles = make_articles({"a": (2018, {2018: 1})})
        before = articles.copy()
        citations_since_publication(articles)
        pd.testing.assert_frame_equal(articles, before)


class TestValidation:
    def test_raises_without_citation_columns(self):
        articles = pd.DataFrame({"PublicationYear": [2018]}, index=["a"])
        with pytest.raises(ValueError, match="Citations20XX"):
            citations_since_publication(articles)

    def test_raises_without_publication_year(self):
        articles = pd.DataFrame({"Citations2018": [1]}, index=["a"])
        with pytest.raises(ValueError, match="PublicationYear"):
            citations_since_publication(articles)


class TestFeatureMatrix:
    """`build_feature_matrix` - age now comes from `weeks_through_shared_year`, not raw
    `Pub2UpdateTime` (which is anchored to each article's own, differently-timed `LastUpdate`)."""

    def _make_combined(self):
        combined = make_articles(
            {"a": (2018, {}), "b": (2019, {})},
            last_update={"a": "2021-06-01", "b": "2021-06-01"},
            publication_date={"a": "2018-01-01", "b": "2019-06-01"},
        )
        combined["is_sharing_data"] = [0, 1]
        combined["data_sharing_class"] = ["NONE", "FIXATION"]
        combined["HasUSAuthor"] = [0, 1]
        combined["IsOpenAccess"] = [1, 1]
        combined["HasPreprint"] = [0, 1]
        combined[VENUE_IMPACT_METRIC] = [1.5, 2.5]
        combined["VenueName"] = ["Journal A", "Journal B"]
        combined["NumAuthors"] = [2, 3]
        return combined

    def test_age_matches_weeks_through_shared_year(self):
        combined = self._make_combined()
        result = build_feature_matrix(combined)
        weeks, _ = weeks_through_shared_year(combined)
        assert np.allclose(result["log(Weeks Since Pub.)"], np.log(weeks))

    def test_older_article_reports_more_weeks(self):
        combined = self._make_combined()
        result = build_feature_matrix(combined)
        assert result.loc["a", "log(Weeks Since Pub.)"] > result.loc["b", "log(Weeks Since Pub.)"]


class TestToSmfColumns:
    """`to_smf_columns` - the generic `smf.ols`-safe renamer, shared by any DV-attached frame."""

    def test_spaces_dots_and_parens_are_stripped(self):
        df = pd.DataFrame(columns=["Is Sharing Data", "log(Weeks Since Pub.)", "Venue Impact"])
        result = to_smf_columns(df)
        assert list(result.columns) == ["is_sharing_data", "log_weeks_since_pub", "venue_impact"]

    def test_does_not_mutate_the_input(self):
        df = pd.DataFrame({"Has US Author": [1]})
        before = df.copy()
        to_smf_columns(df)
        pd.testing.assert_frame_equal(df, before)

    def test_values_are_untouched(self):
        df = pd.DataFrame({"Venue Impact": [1.5, 2.5]})
        result = to_smf_columns(df)
        assert list(result["venue_impact"]) == [1.5, 2.5]


class TestCitationsFrame:
    """`build_citations_frame` - the shared-year citation DV, renamed for `smf.ols` via
    `to_smf_columns`. Notebook 07's regression is reported in the manuscript, so this frame's
    shape, columns, and values must not drift silently."""

    def _make_combined(self, total_citations):
        # years must cover through the shared year (2020, from the 2021-06-01 census below)
        return make_articles(
            {a: (2018, {2018: c}) for a, c in total_citations.items()},
            years=range(2018, 2021),
            last_update={a: "2021-06-01" for a in total_citations},
            total_citations=total_citations,
        )

    def test_column_names_match_the_regression_formulas(self):
        # notebook 07 fits `log_citations ~ C(sharing_class) + is_open_access + has_preprint +
        # has_us_author + venue_impact + log_weeks_since_pub + log_number_of_authors`; if the
        # rename chain drifts, the formula fails deep inside statsmodels instead of here
        combined = self._make_combined({"a": 10, "b": 20})
        features = pd.DataFrame(
            {
                "Is Sharing Data": [0, 1],
                "Sharing Class": ["NONE", "FIXATION"],
                "Has US Author": [0, 1],
                "Is Open Access": [1, 1],
                "Has Preprint": [0, 1],
                "Venue Impact": [1.5, 2.5],
                "log(Weeks Since Pub.)": [5.0, 6.0],
                "log(Number of Authors)": [1.0, 1.4],
            },
            index=combined.index,
        )
        result = build_citations_frame(combined, features)
        assert set(result.columns) == {
            "is_sharing_data", "sharing_class", "has_us_author", "is_open_access",
            "has_preprint", "venue_impact", "log_weeks_since_pub", "log_number_of_authors",
            "log_citations",
        }

    def test_shape_and_index_match_the_feature_matrix(self):
        combined = self._make_combined({"a": 1, "b": 2, "c": 3})
        features = pd.DataFrame({"Venue Impact": [1.0, 2.0, 3.0]}, index=combined.index)
        result = build_citations_frame(combined, features)
        assert result.shape == (3, 2)   # venue_impact + log_citations
        assert list(result.index) == ["a", "b", "c"]

    def test_citations_are_log1p_of_the_shared_year_cumulative_count(self):
        combined = self._make_combined({"a": 0, "b": 9})
        features = pd.DataFrame({"Venue Impact": [1.0, 2.0]}, index=combined.index)
        cumulative, _ = citations_through_shared_year(combined)
        result = build_citations_frame(combined, features)
        assert np.allclose(result["log_citations"], np.log1p(cumulative))
        # log1p keeps uncited articles finite, which plain log would not
        assert result.loc["a", "log_citations"] == 0.0
        assert np.isclose(result.loc["b", "log_citations"], np.log(10))

    def test_does_not_mutate_the_feature_matrix(self):
        combined = self._make_combined({"a": 1, "b": 2})
        features = pd.DataFrame({"Venue Impact": [1.0, 2.0]}, index=combined.index)
        before = features.copy()
        build_citations_frame(combined, features)
        pd.testing.assert_frame_equal(features, before)


class TestCitationsThroughSharedYear:
    """`citations_through_shared_year` - the intended `TotalCitations` replacement."""

    def test_shared_year_is_the_last_full_year_before_the_earliest_census(self):
        # earliest LastUpdate is Nov 2025 -> 2025 isn't guaranteed complete for that article yet
        articles = make_articles(
            {"a": (2018, {}), "b": (2019, {})},
            years=range(2017, 2025),
            last_update={"a": "2025-11-06", "b": "2026-01-15"},
            total_citations={"a": 0, "b": 0},
        )
        _, shared_year = citations_through_shared_year(articles)
        assert shared_year == 2024

    def test_cumulative_sums_publication_year_through_shared_year(self):
        articles = make_articles(
            {"a": (2018, {2018: 2, 2019: 3, 2020: 1, 2024: 1, 2025: 5})},
            years=range(2018, 2026),
            last_update={"a": "2025-11-06"},
            total_citations={"a": 20},
        )
        cumulative, shared_year = citations_through_shared_year(articles)
        assert shared_year == 2024
        assert cumulative.loc["a"] == 7      # 2 + 3 + 1 + 1, the 2025 citations are excluded

    def test_pre_publication_citations_are_dropped(self):
        # default `years` is 2017-2020; LastUpdate in 2021 keeps the shared year (2020) in range
        articles = make_articles(
            {"a": (2019, {2017: 3, 2019: 4})},
            last_update={"a": "2021-06-01"},
            total_citations={"a": 4},
        )
        cumulative, _ = citations_through_shared_year(articles)
        assert cumulative.loc["a"] == 4      # the stray pre-publication 3 is dropped

    def test_missing_cell_within_range_reads_as_zero(self):
        articles = make_articles(
            {"a": (2017, {2017: 2, 2019: 1})},
            last_update={"a": "2021-06-01"},
            total_citations={"a": 3},
        )
        cumulative, _ = citations_through_shared_year(articles)
        assert cumulative.loc["a"] == 3      # missing 2018 reads as 0, not NaN

    def test_never_cited_article_gets_zero_not_dropped(self):
        # "b" has no value in any Citations20XX column - a real zero, not a fetch failure -
        # while "a" carries citations so the columns exist at all in this frame
        articles = make_articles(
            {"a": (2018, {2019: 5}), "b": (2018, {})},
            last_update={"a": "2021-06-01", "b": "2021-06-01"},
            total_citations={"a": 5, "b": 0},
        )
        cumulative, _ = citations_through_shared_year(articles)
        assert list(cumulative.index) == ["a", "b"]   # "b" is present, not dropped
        assert cumulative.loc["b"] == 0

    def test_cumulative_never_exceeds_total_citations(self):
        # regression guard: a broken input where the partial-year sum overshoots the vendor total
        articles = make_articles(
            {"a": (2018, {2018: 10})},
            years=range(2018, 2020),
            last_update={"a": "2020-06-01"},   # -> shared year 2019, within the 2018-2019 columns
            total_citations={"a": 5},          # inconsistent with the 10 in Citations2018
        )
        with pytest.raises(ValueError, match="exceed TotalCitations"):
            citations_through_shared_year(articles)

    def test_input_is_not_mutated(self):
        articles = make_articles(
            {"a": (2018, {2018: 1})},
            last_update={"a": "2021-06-01"},
            total_citations={"a": 1},
        )
        before = articles.copy()
        citations_through_shared_year(articles)
        pd.testing.assert_frame_equal(articles, before)

    def test_index_is_preserved(self):
        articles = make_articles(
            {"c": (2017, {}), "a": (2018, {}), "b": (2019, {})},
            last_update={"c": "2021-06-01", "a": "2021-06-01", "b": "2021-06-01"},
            total_citations={"c": 0, "a": 0, "b": 0},
        )
        cumulative, _ = citations_through_shared_year(articles)
        assert list(cumulative.index) == ["c", "a", "b"]
        assert cumulative.index.name == "article"

class TestCitationsThroughSharedYearValidation:
    def test_raises_without_citation_columns(self):
        articles = pd.DataFrame(
            {"PublicationYear": [2018], "LastUpdate": pd.to_datetime(["2025-06-01"], utc=True),
             "TotalCitations": [0]},
            index=["a"],
        )
        with pytest.raises(ValueError, match="Citations20XX"):
            citations_through_shared_year(articles)

    @pytest.mark.parametrize("missing_column", ["PublicationYear", "LastUpdate", "TotalCitations"])
    def test_raises_without_a_required_column(self, missing_column):
        articles = make_articles(
            {"a": (2018, {2018: 1})}, last_update={"a": "2025-06-01"}, total_citations={"a": 1}
        )
        with pytest.raises(ValueError, match=missing_column):
            citations_through_shared_year(articles.drop(columns=[missing_column]))

    def test_raises_on_missing_last_update(self):
        articles = make_articles(
            {"a": (2018, {2018: 1}), "b": (2018, {2018: 1})},
            last_update={"a": "2025-06-01", "b": "2025-06-01"},
            total_citations={"a": 1, "b": 1},
        )
        articles.loc["b", "LastUpdate"] = pd.NaT
        with pytest.raises(ValueError, match="LastUpdate"):
            citations_through_shared_year(articles)

    def test_raises_when_shared_year_outruns_available_citation_columns(self):
        # every article censused in 2020 -> shared year 2019, but the frame only has 2017 data
        articles = make_articles(
            {"a": (2017, {2017: 1})},
            years=range(2017, 2018),
            last_update={"a": "2020-01-01"},
            total_citations={"a": 1},
        )
        with pytest.raises(ValueError, match="more recent than the latest available"):
            citations_through_shared_year(articles)


class TestWeeksThroughSharedYear:
    """`weeks_through_shared_year` - the intended `Pub2UpdateTime` replacement."""

    def test_weeks_run_to_the_start_of_the_year_after_shared_year(self):
        # shared year 2024 (earliest census Nov 2025) -> cutoff is 2025-01-01
        articles = make_articles(
            {"a": (2018, {})},
            last_update={"a": "2025-11-06"},
            publication_date={"a": "2024-01-01"},
        )
        weeks, shared_year = weeks_through_shared_year(articles)
        assert shared_year == 2024
        assert weeks.loc["a"] == pytest.approx(366 / 7)   # 2024-01-01 -> 2025-01-01, a leap year

    def test_two_articles_share_the_same_cutoff(self):
        articles = make_articles(
            {"old": (2017, {}), "new": (2019, {})},
            last_update={"old": "2021-06-01", "new": "2021-06-01"},
            publication_date={"old": "2018-01-01", "new": "2020-01-01"},
        )
        weeks, shared_year = weeks_through_shared_year(articles)
        assert shared_year == 2020
        # both cross the same 2021-01-01 cutoff, so "new" (published a year later) is younger
        assert weeks.loc["old"] > weeks.loc["new"]

    def test_raises_when_published_after_the_shared_year_ends(self):
        articles = make_articles(
            {"a": (2020, {})},
            last_update={"a": "2021-06-01"},          # shared year 2020, cutoff 2021-01-01
            publication_date={"a": "2021-03-01"},     # published after the cutoff
        )
        with pytest.raises(ValueError, match="published after the shared year"):
            weeks_through_shared_year(articles)

    def test_raises_without_publication_date(self):
        articles = make_articles(
            {"a": (2018, {})}, last_update={"a": "2025-06-01"}
        )
        with pytest.raises(ValueError, match="PublicationDate"):
            weeks_through_shared_year(articles)

    def test_raises_without_last_update(self):
        articles = make_articles(
            {"a": (2018, {})}, publication_date={"a": "2018-01-01"}
        )
        with pytest.raises(ValueError, match="LastUpdate"):
            weeks_through_shared_year(articles)

    def test_index_is_preserved(self):
        articles = make_articles(
            {"c": (2017, {}), "a": (2018, {}), "b": (2019, {})},
            last_update={"c": "2021-06-01", "a": "2021-06-01", "b": "2021-06-01"},
            publication_date={"c": "2017-06-01", "a": "2018-06-01", "b": "2019-06-01"},
        )
        weeks, _ = weeks_through_shared_year(articles)
        assert list(weeks.index) == ["c", "a", "b"]
        assert weeks.index.name == "article"


class TestFrozenMetadataGuard:
    def test_raises_when_the_frozen_snapshot_is_missing(self, tmp_path, monkeypatch):
        # guards the worst failure mode in the project: prepare_data would otherwise re-query
        # OpenAlex and silently write a new snapshot with today's citation counts
        monkeypatch.setattr(dataset, "METADATA_PATH", tmp_path / "does_not_exist.csv")
        with pytest.raises(FileNotFoundError, match="Refusing to continue"):
            dataset._require_frozen_metadata()

    def test_passes_when_the_snapshot_is_present(self, tmp_path, monkeypatch):
        snapshot = tmp_path / "Godwin_2025_metadata.csv"
        snapshot.write_text("", encoding="utf8")
        monkeypatch.setattr(dataset, "METADATA_PATH", snapshot)
        dataset._require_frozen_metadata()   # must not raise


class TestFwciWithZerosImputed:
    """`fwci_with_zeros_imputed` - the Dengler (2024) half-minimum-non-zero-FWCI imputation."""

    def test_per_year_rule_uses_that_years_own_minimum(self):
        combined = pd.DataFrame(
            {
                "PublicationYear": [2018, 2018, 2019, 2019],
                "FieldWeightedCitationIndex": [0.0, 0.4, 2.0, 0.0],
            },
            index=["a", "b", "c", "d"],
        )
        result = fwci_with_zeros_imputed(combined)
        assert result.loc["a"] == pytest.approx(0.2)   # half of 2018's own non-zero minimum, 0.4
        assert result.loc["d"] == pytest.approx(1.0)   # half of 2019's own non-zero minimum, 2.0

    def test_falls_back_to_global_minimum_when_year_has_no_non_zero_value(self):
        combined = pd.DataFrame(
            {
                "PublicationYear": [2018, 2018, 2019],
                "FieldWeightedCitationIndex": [0.0, 0.0, 0.6],
            },
            index=["a", "b", "c"],
        )
        result = fwci_with_zeros_imputed(combined)
        # 2018 has no non-zero FWCI at all, so both "a" and "b" fall back to the global minimum
        assert result.loc["a"] == pytest.approx(0.3)
        assert result.loc["b"] == pytest.approx(0.3)

    def test_non_zero_values_pass_through_untouched(self):
        combined = pd.DataFrame(
            {"PublicationYear": [2018, 2019], "FieldWeightedCitationIndex": [1.5, 2.5]},
            index=["a", "b"],
        )
        result = fwci_with_zeros_imputed(combined)
        assert list(result) == [1.5, 2.5]

    def test_index_and_name_are_set(self):
        combined = pd.DataFrame(
            {"PublicationYear": [2018], "FieldWeightedCitationIndex": [1.0]},
            index=pd.Index(["a"], name="article"),
        )
        result = fwci_with_zeros_imputed(combined)
        assert result.index.name == "article"
        assert result.name == "fwci_with_zeros_imputed"

    def test_input_is_not_mutated(self):
        combined = pd.DataFrame(
            {"PublicationYear": [2018, 2018], "FieldWeightedCitationIndex": [0.0, 0.4]},
            index=["a", "b"],
        )
        before = combined.copy()
        fwci_with_zeros_imputed(combined)
        pd.testing.assert_frame_equal(combined, before)


class TestFwciWithZerosImputedValidation:
    def test_raises_without_fwci_column(self):
        combined = pd.DataFrame({"PublicationYear": [2018]}, index=["a"])
        with pytest.raises(ValueError, match="FieldWeightedCitationIndex"):
            fwci_with_zeros_imputed(combined)

    def test_raises_without_publication_year(self):
        combined = pd.DataFrame({"FieldWeightedCitationIndex": [1.0]}, index=["a"])
        with pytest.raises(ValueError, match="PublicationYear"):
            fwci_with_zeros_imputed(combined)

    def test_raises_on_negative_fwci(self):
        combined = pd.DataFrame(
            {"PublicationYear": [2018, 2018], "FieldWeightedCitationIndex": [-0.1, 0.4]},
            index=["a", "b"],
        )
        with pytest.raises(ValueError, match="negative"):
            fwci_with_zeros_imputed(combined)

    def test_raises_when_no_non_zero_value_exists(self):
        combined = pd.DataFrame(
            {"PublicationYear": [2018, 2018], "FieldWeightedCitationIndex": [0.0, 0.0]},
            index=["a", "b"],
        )
        with pytest.raises(ValueError, match="non-zero"):
            fwci_with_zeros_imputed(combined)


class TestVenueCorrection:
    def test_corrected_article_takes_the_journals_fields(self, monkeypatch):
        dataset._prepare_analytical_dataset()      # puts `data/` on the path
        import prepare_data

        monkeypatch.setattr(prepare_data, "_VENUE_CORRECTIONS", {"10.1234/wrong": "S1"})
        merged = pd.DataFrame({
            "DOI": ["https://doi.org/10.1234/right", "https://doi.org/10.1234/WRONG"],
            "VenueID": ["S1", "S9"], "VenueName": ["Journal", "Repository"],
            "Venue2yrMeanCitedness": [1.6, 0.6], "VenueHIndex": [50, 900], "VenueI10Index": [280, 9000],
        })
        result = prepare_data._correct_venue(merged)
        columns = prepare_data._VENUE_COLUMNS
        assert result.loc[1, columns].tolist() == result.loc[0, columns].tolist()
        assert merged.loc[1, "VenueName"] == "Repository"


class TestSharingCorrection:
    def test_reclassifying_a_nonsharing_article_also_flags_it_as_sharing(self, monkeypatch):
        dataset._prepare_analytical_dataset()      # puts `data/` on the path
        import prepare_data

        monkeypatch.setattr(prepare_data, "_SHARING_CORRECTIONS", {"10.1234/a": "FIXATION"})
        merged = pd.DataFrame({
            "DOI": ["https://doi.org/10.1234/A", "https://doi.org/10.1234/b"],
            "data_sharing_class": ["NONE", "NONE"], "is_sharing_data": [False, False],
            "is_sharing_anything": [False, True],
        })
        result = prepare_data._correct_sharing_class(merged)
        assert result["data_sharing_class"].tolist() == ["FIXATION", "NONE"]
        assert result["is_sharing_data"].tolist() == [True, False]
        assert result["is_sharing_anything"].tolist() == [True, True]      # the second shared materials only
