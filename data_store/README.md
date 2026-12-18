# Eye-Movement Data-Sharing Corpus
A dataset of **234 visual-search eye-tracking articles** published between 2017 and 2022, each coded for what
research data its authors shared, and joined to bibliometric indicators from
[OpenAlex](https://openalex.org).

It exists to answer one question: do articles that share their data get cited more? The sharing coding comes
from the open-science audit of

> Godwin, H. J., et al. (2025). *Behavior Research Methods*, 57(9), 235.
> <https://doi.org/10.3758/s13428-025-02759-3>

and the citation indicators, the preprint detection and the analytic sample were added for the accompanying
report, *Incentivizing Open Science: Examining the Open Data Citation Advantage in Visual Search Research*
(Behavior Research Methods *under review*;
preprint at <https://osf.io/preprints/psyarxiv/q8jrd>).<br>
If you use this file, please cite both: Godwin et al. for the sharing coding, and the report for the joined dataset.

## How it was curated
Godwin et al. screened the visual-search eye-tracking literature and hand-coded, for every article, whether
the authors *claimed* to share data and whether data could *actually* be found, down to the granularity of
what was shared (by fixation, by trial, or by participant). Their spreadsheet is the starting point. Each
surviving article was then looked up in OpenAlex and its metadata attached.

The exclusion cascade, in order, with the number of articles remaining after each step:

| Step | Remaining |
|---|---|
| Godwin et al.'s corpus, after dropping records with neither a title nor a link, de-duplicating on title and link, and removing unpublished entries | 525 |
| Primary human research **and** visual search **and** eye tracking (all three coded `YES`) | 256 |
| Published 2017-2022 (by Godwin et al.'s `YEAR_PUBLISHED`) | 251 |
| OpenAlex lookup succeeded | 240 |
| Not retracted | 240 |
| Unique DOI (one copy kept per duplicate) | **234** |

Two consequences of that cascade are worth knowing. The year filter uses Godwin et al.'s `YEAR_PUBLISHED`,
while OpenAlex's `PublicationDate` reflects online-first appearance, so ten articles carry an OpenAlex date in
2016; they are **deliberately retained**, so that the sample matches the original curation. And because the
retraction and type filters have already been applied, `IsRetracted` is `False` and `PublicationType` is
`article` for every row.

Articles that shared at more than one granularity are classified at the **finest** level available
(fixation > trial > participant), so the groups never double-count:

| `data_sharing_class` | Articles |
|---|---|
| `NONE` | 152 |
| `FIXATION` | 33 |
| `TRIAL` | 26 |
| `PARTICIPANT` | 23 |
| **Total sharing** | **82** |

### Size and snapshot
**234 rows x 81 columns.** Citation counts are a frozen OpenAlex snapshot, queried article by article in late
August and early September 2026; each row's own census timestamp is in `LastUpdate` (these run from 15 August
to 1 September 2026). Citation counts move over time, so any number you compute will differ from a fresh query
against OpenAlex today. That is why the snapshot is frozen rather than re-fetched.

### Source files in this folder
Only the source files are tracked here. The `*.parquet` frames are derived from them and are rebuilt on demand
(run any notebook, or call `load_or_build(rebuild=True)` from `analysis/`; see `helpers/dataset.py`).

| File | What it is |
|---|---|
| `Godwin_2025_dataset.xlsx` | **Not our data: the hand-coded spreadsheet of Godwin et al. (2025).** A frozen, unmodified copy of `Database/Results.xlsx` from their OSF project, <https://osf.io/5tmey/> (downloaded 18 December 2026; 115,489 bytes; MD5 `15f4dced06b6b8c2cdc05651e3db56b1`; one sheet, `Collated Attempts Final_28_Marc`, 693 rows x 41 columns). |
| `Godwin_2025_metadata.csv` | The frozen OpenAlex snapshot: one row for each of the 525 records in Godwin et al.'s corpus, queried on 2 September 2026. OpenAlex data are released under CC0. It is never re-queried (see "Size and snapshot"). |

The spreadsheet was created and is owned by Godwin et al.; it is included only so that the analysis reproduces
from a fixed starting point, and no rights to it are claimed here. The OSF project lists no license. If you
use it, cite

> Godwin, H. J., Dewis, H., Darch, P. T., Hout, M. C., Ernst, D., Broadbent, P., Papesh, M., & Wolfe, J. M.
> (2025). A sharing practices review of the visual search and eye movements literature reveals recommendations
> for our field and others. *Behavior Research Methods*, 57(9), 235.

and prefer the OSF original as your source.

## Data Integrity
Three known problems in the data, recorded here so that anyone reusing the corpus can see what was
removed, lost or corrected.

### Duplicate Records
Thirteen articles appear **twice** in Godwin et al.'s spreadsheet, typically once keyed by a bare DOI with a
title, and once by a publisher URL with the title missing. Because both the link and the title differ between
the two copies, de-duplicating on `(PAPER_LINK, PAPER_TITLE)` does not catch them. The pairs fall into three
classes:

1. **Unmarked, 8 pairs.** OpenAlex resolves both copies to the same DOI, which is why the exclusion cascade
   reports "duplicate DOIs". Five of the eight carry conflicting sharing codes (one copy recording a
   granularity, the other none), so a naive keep-first de-duplication would change an article's classification
   depending on row order; `prepare_data._SHARING_CORRECTIONS` therefore pins the class for all eight by DOI (and, below, for the four † pairs).
   The cascade's own dedup step only sees six of them: for `10.1177/1747021820919351` and
   `10.3758/s13423-021-01920-1` one copy had already failed the topic, year or retraction filter, so the pair
   was never compared. My article states *6 articles* were duplicates for that reason.
2. **† (4 pairs).** OpenAlex could not resolve the URL copy (see Incorrect Records), so the pair never
   collapsed and the match rests on its manually recovered DOI. The article is in the N = 234 sample through
   the copy that has metadata, and `_SHARING_CORRECTIONS` pins its class, as for the unmarked pairs. For two of the
   four the codes of the two copies agree, so the class is unchanged. **‡** marks the two where they do not: the copy
   with metadata is coded NONE, whereas the URL copy records fixation-level data (`10.1037/xhp0000618` and
   `10.1167/18.13.11`; confirmed against their OSF projects), so both are pinned to FIXATION.
3. **§ (1 pair).** Also matched only through the recovered DOI, but neither copy is in the sample:
   `10.1167/17.12.8` is excluded because the copy with metadata is coded as not human research, whereas the
   URL copy codes it as an eligible human eye-tracking study with trial-level data, which is the correct one.
   The article is excluded from analysis based on this mismatch. It is not in `_SHARING_CORRECTIONS`, whose guard
   raises on a DOI that is not in the sample.

Row numbers are 0-based positions in the source sheet; add 2 for the Excel row number.

| Kept Row | Duplicate Row | DOI                             | Title                                                                                                                                           | Authors                                                              | Sharing codes             |
|----------|---------------|---------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------|---------------------------|
| 10       | 86            | 10.3758/s13414-018-1579-7       | Lack of free choice reveals the cost of multiple-target search within and across feature dimensions                                             | Ort, E; Fahrenfort, JJ; Olivers, CNL                                 | FIXATION / FIXATION       |
| 21       | 82            | 10.3758/s13423-021-01944-7      | Understanding the collinear masking effect in visual search through eye tracking                                                                | Hsiao, JH; Chan, AB; An, J; Yeh, S; Jingling, L                      | PARTICIPANT / PARTICIPANT |
| 75       | 84            | 10.1038/s41598-018-37548-w      | Searchers adjust their eye-movement dynamics to target characteristics in natural scenes                                                        | Rothkegel, LOM; Schütt, HH; Trukenbrod, HA; Wichmann, FA; Engbert, R | FIXATION / FIXATION       |
| 83       | 109           | 10.3758/s13414-017-1328-3       | Comparing visual search and eye movements in bilinguals and monolinguals                                                                        | Ratiu, I; Hout, MC; Walenchok, SC; Azuma, T; Goldinger, SD           | FIXATION / NONE           |
| 88       | 216           | 10.3758/s13414-017-1354-1       | Categorical templates are more useful when features are consistent: Evidence from eye movements during search for societally important vehicles | Hout, MC; Robbins, A; Godwin, HJ; Fitzsimmons, G; Scarince, C        | FIXATION / NONE           |
| 98       | 358           | 10.1177/1747021820919351        | Dynamics of attentional and oculomotor orienting in visual foraging tasks                                                                       | Tagu, J; Kristjánsson, Á                                             | FIXATION / NONE           |
| 99       | 295           | 10.3758/s13423-021-01920-1      | Eye-movements reveal semantic interference effects during the encoding of naturalistic scenes in long-term memory                               | Mikhailova, A; Raposo, A; Della Sala, S; Coco, MI                    | TRIAL / NONE              |
| 104      | 217           | 10.3758/s13414-021-02336-8      | Comparing imagery and perception: Using eye movements to dissociate mechanisms in search                                                        | Cochrane, BA; Wang, C; Pratt, J; Milliken, B; Sun, H                 | TRIAL / NONE              |
| 0 †      | 1             | 10.1167/jov.20.7.8              | How spatial frequencies and color drive object search in real-world scenes: A new eye-movement corpus                                           | Cajar, A; Engbert, R; Laubrock, J                                    | FIXATION / FIXATION       |
| 53 †     | 101           | 10.1016/j.cognition.2021.104935 | The selection balance: Contrasting value, proximity and priming in a multitarget foraging task                                                  | Tagu, J; Kristjánsson, Á                                             | FIXATION / FIXATION       |
| 107 †‡   | 94            | 10.1167/18.13.11                | Anchoring visual search in scenes: Assessing the role of anchor objects on eye movements during visual search                                   | Boettcher, SEP; Draschkow, D; Dienhart, E; Vo, MLH                   | NONE / FIXATION           |
| 127 †‡   | 91            | 10.1037/xhp0000618              | Expectations and Perceptual Priming in a Visual Search Task: Evidence From Eye Movements and Behavior                                           | Shurygina, O; Kristjansson, A; Tudge, L; Chetverikov, A              | NONE / FIXATION           |
| 379 §    | 79            | 10.1167/17.12.8                 | To search or to like: Mapping fixations to differentiate two forms of incidental scene memory                                                   | Choe, KW; Kardan, O; Kotabe, HP; Henderson, JM; Berman, MG           | NONE / TRIAL              |

### Incorrect Records
Eleven records passed the topic and year filters but could not be matched to OpenAlex automatically, because Godwin
et al.'s sheet gave **no title and no authors, only a link**, so they were initially dropped from analysis. Nine of
the links could not be resolved at all, because the publisher blocks automated requests; the remaining two yielded a
malformed DOI that OpenAlex answered with a 404.<br>
I manually recovered the DOIs and titles for these eleven, but these records remain excluded from the $N=234$ sample (four of the articles are in it through their other
copy, see Duplicate Records), and this table exists so that the loss is visible and the records are recoverable.

| Row | Title                                                                                                                          | Correct DOI                     | Godwin class | Why the lookup failed                                               | Broken Link                                     |
|-----|--------------------------------------------------------------------------------------------------------------------------------|---------------------------------|--------------|---------------------------------------------------------------------|-------------------------------------------------|
| 1   | How spatial frequencies and color drive object search in real-world scenes: A new eye-movement corpus                          | 10.1167/jov.20.7.8              | FIXATION     | publisher blocked the URL                                           | jov.arvojournals.org/…articleid=2770293         |
| 79  | To search or to like: Mapping fixations to differentiate two forms of incidental scene memory                                  | 10.1167/17.12.8                 | TRIAL        | publisher blocked the URL                                           | jov.arvojournals.org/…articleid=2657481         |
| 85  | Correction to Muhl-Richardson et al. (2018)                                                                                    | 10.1037/xap0000235              | FIXATION     | 404: a **trailing period**, which `DOI_PATTERN` captures            | 10.1037/xap0000235.                             |
| 89  | Saliency-Aware Subtle Augmentation Improves Human Visual Search Performance in VR                                              | 10.3390/brainsci11030283        | FIXATION     | publisher blocked the URL                                           | mdpi.com/2076-3425/11/3/283                     |
| 91  | Expectations and perceptual priming in a visual search task: Evidence from eye movements and behavior                          | 10.1037/xhp0000618              | FIXATION     | publisher blocked the URL                                           | psycnet.apa.org/record/2019-10303-001           |
| 92  | Assessing how visual search entropy and engagement predict performance in a multiple-objects tracking air traffic control task | 10.1016/j.chbr.2021.100127      | TRIAL        | publisher blocked the URL                                           | sciencedirect.com/…S2451958821000750            |
| 93  | Pupil Size Reflects Exploration and Exploitation in Visual Search (and It's Like Object-Based Attention)                       | 10.1101/2021.02.05.429946       | FIXATION     | 404: the link carries the **version suffix** `v1`                   | biorxiv.org/content/10.1101/2021.02.05.429946v1 |
| 94  | Anchoring visual search in scenes: Assessing the role of anchor objects on eye movements during visual search                  | 10.1167/18.13.11                | FIXATION     | publisher blocked the URL                                           | jov.arvojournals.org/…articleid=2718934         |
| 100 | Spatial attention and spatial short term memory in PSP and Parkinson's disease                                                 | 10.1016/j.cortex.2020.12.019    | NONE         | publisher blocked the URL                                           | sciencedirect.com/…S0010945221000149            |
| 101 | The selection balance: Contrasting value, proximity and priming in a multitarget foraging task                                 | 10.1016/j.cognition.2021.104935 | FIXATION     | publisher blocked the URL                                           | sciencedirect.com/…S0010027721003589            |
| 102 | Active sampling in visual search is coupled to the cardiac cycle                                                               | 10.1016/j.cognition.2019.104149 | FIXATION     | publisher blocked the URL                                           | sciencedirect.com/…S0010027719303233            |

Two of the eleven need more than a corrected DOI:

- **10.1037/xap0000235 is a correction notice, not primary research.** Its sharing codes describe the study
  being corrected, **10.1037/xap0000155** (*Individual differences in search and monitoring for color targets
  in dynamic visual displays*), which is itself absent from Godwin et al.'s corpus. If this record is ever
  recovered, **the correction notice should be replaced by its underlying study**.
- **10.1101/2021.02.05.429946 is a bioRxiv preprint**, not a journal article, and its `YEAR_PUBLISHED` (2019)
  conflicts with the date encoded in its DOI (2021-02-05). It is **excluded from further analyses**.

The loss is not neutral with respect to data sharing. Godwin et al. audited all eleven and found an OSF link
for every one: **ten shared eye-movement data** (eight at fixation level, two at trial level), and the
eleventh shared materials, an experiment and a codebook but no data. Of the nine that are genuine journal
articles (excluding the correction notice and the preprint), four are already in the sample. Adding the other
five would take the sample from 234 to 239 articles, the sharing group from 82 to 86, and the fixation class
from 33 to 35.


### Misattributed Venues
OpenAlex's primary location for one article, `10.16910/jemr.10.1.5`, is the PubMed repository rather than
its journal, *Journal of Eye Movement Research*. `prepare_data._VENUE_CORRECTIONS` reassigns it, copying
`VenueName`, `VenueID`, `Venue2yrMeanCitedness`, `VenueHIndex` and `VenueI10Index` from the journal's other
articles in the same snapshot. The frozen `Godwin_2025_metadata.csv` still records PubMed; the derived
`*.parquet` frames carry the correction.


## Where each column comes from
Three naming conventions, each marking a different origin:

| Convention   | Origin                                 | Count | Examples                                            |
|--------------|----------------------------------------|-------|-----------------------------------------------------|
| `ALL_CAPS`   | Godwin et al.'s hand-coded spreadsheet | 41    | `BY_FIXATION`, `CLAIMED_TO_SHARE`, `YEAR_PUBLISHED` |
| `CamelCase`  | OpenAlex, fetched for this study       | 37    | `TotalCitations`, `VenueName`, `PublicationDate`    |
| `snake_case` | Derived here from the columns above    | 3     | `data_sharing_class`, `is_sharing_data`             |

**One exception to the rule: `DOI` is `ALL_CAPS` but comes from OpenAlex**, not from Godwin et al. Their
spreadsheet identifies articles by `PAPER_LINK` instead. Every other `ALL_CAPS` column is theirs.

The two sources also disagree in coverage in one place worth noting: `PAPER_TITLE` and `AUTHORS` (Godwin et
al.) are missing for 14 articles, whereas OpenAlex's `Authors` is complete for all 234. Prefer the OpenAlex
columns for anything that has to be populated for every row.

## Main columns
The full 81 are mostly Godwin et al.'s fine-grained sharing codes (data formats, open versus closed formats,
search attempts). These are the ones most analyses need.

| Column                                                 | Source              | Type           | Description                                                                                                                          |
|--------------------------------------------------------|---------------------|----------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `DOI`                                                  | OpenAlex            | str            | Resolvable DOI URL. **The recommended key** for joining to other sources                                                             |
| `OpenAlexID`                                           | OpenAlex            | str            | OpenAlex work ID, e.g. `W2982222209`                                                                                                 |
| `PAPER_LINK`                                           | Godwin              | str            | The bare DOI or URL as recorded in the original sheet                                                                                |
| `PAPER_TITLE`                                          | Godwin              | str            | Article title (missing for 14 rows)                                                                                                  |
| `AUTHORS` / `Authors`                                  | Godwin / OpenAlex   | str            | Semicolon-separated author list; the OpenAlex one is complete                                                                        |
| `NumAuthors`                                           | OpenAlex            | float          | Number of authors                                                                                                                    |
| `HasUSAuthor`                                          | OpenAlex            | bool           | Any author with a U.S. affiliation                                                                                                   |
| `YEAR_PUBLISHED`                                       | Godwin              | float          | Publication year as coded by Godwin et al.; **the year the sample was filtered on**                                                  |
| `PublicationDate`                                      | OpenAlex            | datetime (UTC) | Publication date, online-first                                                                                                       |
| `PublicationYear`                                      | OpenAlex            | float          | Year of `PublicationDate`; 2016 for ten online-first articles                                                                        |
| `TotalCitations`                                       | OpenAlex            | float          | Citations as of that row's `LastUpdate`                                                                                              |
| `Citations2016` ... `Citations2026`                    | OpenAlex            | float          | Citations received in each calendar year. `Citations2013`-`Citations2015` exist but are empty, and `Citations2026` is a partial year |
| `FieldWeightedCitationIndex`                           | OpenAlex            | float          | FWCI: citations relative to the field and year average, where 1.0 is average. Exactly 0 for five articles                            |
| `LastUpdate`                                           | OpenAlex            | datetime (UTC) | When this row was fetched                                                                                                            |
| `Pub2UpdateTime`                                       | OpenAlex            | timedelta      | `LastUpdate` minus `PublicationDate`, i.e. exposure time                                                                             |
| `IsOpenAccess`                                         | OpenAlex            | bool           | OpenAlex's `is_oa`: true if **any** free-to-read version exists, including a repository copy                                         |
| `HasPreprint`                                          | OpenAlex + CrossRef | bool           | A matched preprint, found by a three-stage search (OpenAlex, CrossRef, repository). 47 articles (20.1%)                              |
| `PreprintSources`                                      | OpenAlex + CrossRef | str            | Which stage found the preprint, and where                                                                                            |
| `VenueName` / `VenueID`                                | OpenAlex            | str            | Journal, 22 distinct venues |
| `Venue2yrMeanCitedness`                                | OpenAlex            | float          | Two-year mean citedness, used as a journal-impact proxy. **A current value, not the value at publication**                           |
| `VenueHIndex` / `VenueI10Index`                        | OpenAlex            | float          | Other journal-level indicators                                                                                                       |
| `Topics`                                               | OpenAlex            | str            | OpenAlex topic IDs with scores, as a stringified dict                                                                                |
| `CLAIMED_TO_SHARE`                                     | Godwin              | str            | `YES` / `NO`: did the article say data were available                                                                                |
| `ACTUALLY_SHARED`                                      | Godwin              | str            | `YES` / `NO`: could the data be found                                                                                                |
| `BY_FIXATION` / `BY_TRIAL` / `BY_PPT`                  | Godwin              | str            | `YES` / `NO` per granularity of shared data                                                                                          |
| `CODE` / `MATERIALS` / `EXPERIMENT` / `CODEBOOK_GUIDE` | Godwin              | str            | `YES` / `NO` for other shared research outputs                                                                                       |
| `SHARING_LINK` / `SHARING_LOCATION` / `OSF_ID`         | Godwin              | str            | Where the data were found (OSF, GitHub, ...)                                                                                         |
| `data_sharing_class`                                   | derived             | str            | `NONE`, `PARTICIPANT`, `TRIAL` or `FIXATION`, at the **finest** granularity shared                                                   |
| `is_sharing_data`                                      | derived             | bool           | `data_sharing_class != "NONE"`: shared eye-movement data at some granularity                                                         |
| `is_sharing_anything`                                  | derived             | bool           | Shared **any** research output, including code or materials but no data                                                              |

Note that `is_sharing_data` and `is_sharing_anything` ask different questions: an article that released only
analysis code is `is_sharing_anything = True` but `is_sharing_data = False`.

## Loading it
The file is Parquet, so you need `pandas` with `pyarrow` (`pip install pandas pyarrow`).

```python
import pandas as pd

articles = pd.read_parquet("combined.parquet")
print(articles.shape)                       # (234, 81)

# the index is a positional id from the source spreadsheet and is not contiguous;
# use the DOI as the key instead
articles = articles.set_index("DOI")

# citations by sharing granularity
print(
    articles
    .groupby("data_sharing_class")["TotalCitations"]
    .agg(["count", "median", "mean"])
)

# citations per calendar year, long format, one row per observed article-year.
# dropna() matters: the year columns are a rectangle, so an article that did not
# exist in a given year has a NaN there rather than a zero
yearly = (
    articles
    .filter(regex=r"^Citations\d{4}$")
    .rename(columns=lambda column: int(column.removeprefix("Citations")))
    .stack()
    .rename("citations")
    .rename_axis(["DOI", "year"])
    .dropna()
    .reset_index()
)
print(yearly.shape)                         # (1387, 3)
```

Four things that will otherwise surprise you. The index is the row's position in the source spreadsheet, is
not contiguous, and means nothing: key on `DOI`. Godwin et al.'s `YES` / `NO` columns are **strings**, not
booleans, and are empty where the question did not apply, so compare with `== "YES"` rather than relying on
truthiness. `Error` is an empty column left over from the fetch, which recorded OpenAlex lookup failures;
those rows were excluded, so it is null throughout. And the per-year columns do not quite sum to
`TotalCitations`: eight articles are short by exactly one citation (5,119 against 5,127 across the corpus),
because OpenAlex's own `cited_by_count` and its year-by-year breakdown are compiled separately. Use
`TotalCitations` for a total up to the `LastUpdate` date, and the year columns for anything about timing, but do not expect them to
reconcile exactly.
