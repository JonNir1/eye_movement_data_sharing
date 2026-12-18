# CLAUDE.md

Guidance for working in this repo. `README.md` covers the scientific background; this file
covers the conventions and invariants the analysis code depends on.

## What this is

Analysis code for a solo-author Brief Report submitted to *Behavior Research Methods*:
"Incentivizing Open Science: Examining the Open Data Citation Advantage in Visual Search
Research" (formerly "Data Sharing and Citation Impact in Visual Search Research"). It extends the open-science
audit of Godwin et al. (2025, *BRM* 57(9):235) by joining their curated corpus with
bibliometric indicators from OpenAlex.

The manuscript itself lives one directory up from the repo (`brief report.docx` is the
current in-progress revision; `brief report.pdf` is the version that was submitted).

## Repository layout

```
data/       acquisition only - OpenAlex/CrossRef fetching, and _api_secrets.py
analysis/   twelve numbered notebooks, one per research question, plus 99_ad_hoc_analyses and helpers/
output/     exported figures
data_store/ source data AND the derived parquet frames (only the two source files and README.md are tracked)
```

**`data_store/` is not safe to delete.** It holds the two irreplaceable source files -
`Godwin_2025_dataset.xlsx` and the frozen `Godwin_2025_metadata.csv` - alongside the
regenerable `*.parquet` frames. To force a rebuild, delete only the parquet files, or call
`load_or_build(rebuild=True)`.

The two source files and `data_store/README.md` are the only tracked files in that directory (`.gitignore`
excludes `data_store/*` and negates those three; it cannot exclude the directory itself, or the negations
would be no-ops). `Godwin_2025_dataset.xlsx` is Godwin et al.'s own file, tracked as an unmodified copy of
their OSF `Database/Results.xlsx` (MD5 `15f4dced06b6b8c2cdc05651e3db56b1`); do not re-save it in Excel, which
changes the bytes. The README is the guide for the public release of the dataset: what the corpus is, how it was curated, which columns come from
Godwin et al. and which from OpenAlex, and the "Data Integrity" record of the duplicate and unretrieved
records (see "Sample construction").

**The parquet cache is a pure function of `(Godwin_2025_dataset.xlsx, Godwin_2025_metadata.csv)`**
- `build_merged()` / `build_analytic_sample()` read only those two files, with no other input and
no dependency on wall-clock time. So it never needs its own backup: given any past copy of the
metadata CSV (the xlsx never changes), `load_or_build(rebuild=True)` reproduces the exact parquet
cache that CSV would have produced.

**Re-fetching the metadata CSV is a deliberate, rare, and consequential action** - it moves the
one thing in this repo that genuinely cannot be reconstructed, and changes every citation-based
number the manuscript reports (N=234, all citation counts, FWCI, ...). Before overwriting the
live `Godwin_2025_metadata.csv`, copy the outgoing file to `Godwin_2025_metadata.backup.csv`
(overwriting *that* is fine - it only ever needs to hold the immediately-prior snapshot, not a
history). After the CSV is replaced, rebuild the parquet cache with `load_or_build(rebuild=True)`
and re-check the "Sample construction" and "Result invariants" numbers below - they are pinned to
whichever snapshot was frozen when they were last verified, and a re-fetch is exactly the kind of
change that can move them.

The notebooks are numbered but independent — each calls `helpers.dataset.load_or_build()`
and runs from a cold kernel. The parquet cache is an optimization, never a dependency
between notebooks.

| Notebook | Question |
|---|---|
| `01_dataset_construction` | What is the corpus, how was it built, and does it match Godwin et al.? |
| `02_feature_descriptives` | What do the article and impact features look like, overall and by sharing status? |
| `03_feature_preprocessing` | How are the continuous features transformed, and does the transformation fix their normality and skewness? |
| `04_feature_correlations` | How do the article features correlate with each other, and is there collinearity among the regression predictors? |
| `05_sharing_and_article_features` | Is sharing associated with other article characteristics? |
| `06_citation_descriptives` | What do the citation and impact outcomes look like, overall and by sharing status, before any modelling? |
| `07_citation_counts` | Do sharing articles accrue more citations, univariately and after adjusting for the other predictors (OLS and mixed-effects models)? |
| `08_fwci` | Do sharing articles score higher on field-weighted impact? |
| `09_results_figures` | The manuscript figures that summarize nb 07 and nb 08 together: sharing vs. non-sharing violins and the supplementary granularity bars |
| `10_citation_dynamics` | When does the advantage appear, and does it persist? |
| `11_granularity_dynamics` | Within the 82 sharing articles, do the three granularities differ in how their yearly citations change over time? |
| `12_cumulative_citations` | Do sharing articles start ahead, in their first year and over their first three years, and does the gap survive adjustment? |
| `99_ad_hoc_analyses` | Would a choice the reported models make change the conclusion? (Not part of the analysis plan; nothing here is reported. Numbered 99 to keep it clear of the research questions. Currently: last-author (lab) clustering.) |

`analysis/helpers/` holds only code that two or more notebooks import (`config`, `dataset`,
`stats`, `plotting`, `r_models`, `dynamics`, `equivalence`). Single-notebook helpers stay inline on purpose. There is no
`__init__.py` anywhere — these are namespace packages, and helper modules use absolute
imports (`from helpers.config import ...`).

## Revision plan (v2)

The submitted version is under major revision (BR-NCR-26-005, resubmit by 09-Feb-2027). The
reviewer's substantive asks: include other known citation predictors rather than testing
sharing alone, stop describing near-significant effects as noteworthy, and add Bayesian
analyses. The notebooks are the work-in-progress answer to that.

Results order in the revised manuscript:

1. feature descriptives and appendix figures (nb 02, with the transformation checks in nb 03)
2. sharing status against the other article features (nb 05)
3. multivariable regression on the shared-year citation count: age and venue dominate, sharing is null (nb 07; four models, see below)
4. FWCI (nb 08), with the main figure for items 3 and 4 and the supplementary granularity figure (nb 09)
5. citation dynamics, year by year post-publication (nb 10)

Decisions already taken, each of which needs re-arguing before it is changed:

- **No fixed k-year window, and no cutoff sensitivity analyses.** An earlier plan added a second
  citation DV: cumulative citations over the first k = 3 post-publication years, k being the
  largest value for which every article has k complete calendar years, with robustness checks
  sweeping k down to 1 and 2. That DV is dropped, and so are the sweeps.

  It answered the same question as nb 07, which already adjusts for exposure with
  `log_weeks_since_pub` rather than equalizing it by construction, so the two were near functions
  of the same counts. Sweeping k, or re-running the shared-year count at an earlier cutoff, only
  discards citations; the temporal question either would gesture at is answered directly by the
  year-by-year model in nb 10. Report the one determined cutoff; do not sweep it.
- **Citation dynamics stays, as a multivariable model.** The reviewer never asked for the
  year-by-year analysis to go, and it is the only thing in the paper that answers *when* an
  advantage appears, which the aggregate DVs cannot. What has to change is how it is fitted: his
  two substantive results-section comments both land on it (include other citation predictors, and
  stop presenting near-significant effects as noteworthy), and the Years 5-7 "marginal" result is
  the clearest instance of what he objected to.
- **No two-stage residualization.** Fit one multivariable model with the citation count as the
  DV. Regressing on venue and then t-testing the residuals gives the right point estimate and
  the wrong standard errors.
- **Venue is modelled four ways in nb 07**, all on `log(1 + citations through the shared year)`:
  OLS with no venue term and standard errors clustered by venue (Model 0), OLS with venue impact as
  a covariate (Model 1), a mixed-effects model with venue as a random intercept (Model 2), and a
  mixed-effects model with both (Model 3). Model 3 is the most conservative.

  **Models 0 and 3 bracket the sharing estimate; neither supersedes the other, and the gap between
  them is not read as a mediated effect.** Venue's causal role is not identified by this corpus. If
  sharing leads to publication in higher-impact venues, venue is a mediator, Model 0 is the total
  association and Model 3 the direct one. If a journal's data policy instead drives whether its
  authors share, venue is a confounder, Model 0 is confounded upward and Model 3 is the estimate of
  interest. Venue sharing rates running from 0% (*Visual Cognition*, *Journal of Eye Movement
  Research*) to 82% (*PLoS ONE*) look more like editorial policy than author choice, so the
  confounder reading is live. Report Model 0 as a bound, not as the preferred estimate.

  The other covariates stay in Model 0 even though they also correlate with sharing, because they
  are not comparable cases: publication age is a common cause of both sharing and citations (and is
  this DV's exposure term), so dropping it would confound rather than decompose, and preprint
  availability is not caused by sharing but reflects the same open-science disposition, placing it
  beside the sharing predictor rather than downstream of it.

  Model 0 handles the within-venue
  correlation in the variance (CR1, t on G - 1 df: 21 for the 22 venues, 19 for the sharers-only
  granularity models), since a random intercept would also condition on venue. The mixed models
  (2 and 3, in nb 07 and nb 08) are fitted by REML, which gives less biased variance components (venue
  variance, ICC, R^2) with only 22 venues; ML would only be needed to compare fixed-effects structures
  by AIC or likelihood ratio, which these notebooks do not do (nb 10's R fits are ML, because its
  time-term comparison changes the fixed effects). **Every statsmodels mixed model (nb 07, 08, 09, 99) is fitted with
  `method="cg"`, never the default optimizer**, which stalls short of the maximum on both citation models (nb 07, Models 2 and 3) and on the
  granularity ones, sometimes while reporting convergence. With `cg` they match lme4. The models fitted in R (nb 10, 11, 12, and the
  last-author models of nb 99) keep lme4's own optimizers: `cg` is not among them, and `nloptwrap`, `bobyqa` and `Nelder_Mead` agree on them
  (the Poisson needs `bobyqa` to converge cleanly). Convergence, R^2 and venue ICC are shown for each, and the sharing effect is compared across all four (AIC/BIC are
  deliberately not used); nb 07 and nb 08 share `helpers.stats.model_diagnostics` and `sharing_effect`
  for this, `pairwise_contrasts` for the three granularity contrasts and `granularity_wald_test` for the omnibus test. The granularity
  comparison repeats the four models on the 82 sharers only (baseline PARTICIPANT), with the pairwise contrasts (two-sided, BH across
  the three within each model) shown before one omnibus Wald test per model.

  **The granularity analyses report Model 1, not Model 3.** The 82 sharers span 20 venues of which 9
  contribute a single article, which is too thin to estimate between-venue variance: a singleton
  venue carries no information toward separating venue variance from residual. The fit shows it:
  the venue variance is small (ICC 0.04 and 0.03 in nb 07, 0.04 and 0.01 in nb 08 for Models 2 and 3). Calling that a
  mixed-effects model overstates what was fitted. The four granularity mixed models are where `method="cg"`
  matters most: statsmodels' default optimizer stalls on the 82 sharers (it stops at a
  log-likelihood 0.8 below the optimum with a venue variance of 0.135 against 0.026, and reports no
  convergence); `cg` agrees with lme4 to the digits printed. One rule for both notebooks, so the two
  granularity analyses match each other; it does break the match with the main analyses, which
  report Model 3, so the Methods or the table note needs a sentence saying why. Nothing hinges on
  it: the omnibus is null under every specification (nb 07 Wald p = 0.26 to 0.46, nb 08 p = 0.10 to 0.24).

  **All three pairwise contrasts are examined, and the omnibus is what gets reported.** With
  PARTICIPANT as baseline the model gives only FIXATION and TRIAL against it, which hides the
  largest gap: for FWCI, TRIAL sits essentially on PARTICIPANT (0.95x) while FIXATION - TRIAL is
  1.77x (p = 0.053), the biggest of the three and still null after FDR (0.142). For citations all
  three are flat (1.17x to 1.46x, p = 0.14 to 0.57). Report the omnibus in the main text and state
  that all three pairwise contrasts were examined with none significant, so the search is visible
  and the reader is not left asking why only two of three appeared; the contrast table itself goes
  to Supplementary S6 with its FDR column. Chasing pairwise contrasts after a null omnibus is
  unprotected testing, and a lone p = 0.053 reported as noteworthy is exactly what the reviewer
  objected to.
- **Citation dynamics is one mixed-effects model of yearly citation flow (nb 10)**, fitted in R with
  lme4 (`helpers.r_models.fit_glmm`) and organized as a story: choose g(k) under the maximal structure,
  interpret it, stress the outcome, stress the family, then plot. The model is `citations ~ is_sharing_data *
  <time> + has_us_author + is_open_access + has_preprint + log_number_of_authors + venue_impact +
  log_weeks_since_pub + <random effects>`. Article age is `log_weeks_since_pub`, as in the other models of
  the article. In the yearly data it is fixed per article (the age at the snapshot, correlating -0.97 with
  the publication year, so it is essentially the cohort), and `k` carries the age of each observation.

  **The primary family is a Gaussian on `log(1 + citations)`, chosen a priori and not by AIC.** Thelwall &
  Wilson (2014) recommend adding one, taking the log and using the general linear model for citation data,
  and their simulations cover this regime (the yearly flow fits a discrete lognormal, mu = 0.63, sigma =
  1.19): there `log(x + 1)` keeps the nominal 5% false-positive rate and is the most powerful trustworthy
  option, while negative binomial regression falsely flags factors about 3x too often at log-SD 1 and about
  half the time at log-SD 2, worsening with sample size, so its conclusions cannot be trusted. The discrete
  lognormal they prefer has no mixed-model implementation, so `log(1 + y)` is the stand-in. The raw-count
  Gaussian, Poisson and negative binomial are robustness fits. AIC is never used to pick the family (a
  Gaussian density is not comparable to a count pmf, nor to a Gaussian on another outcome); it only compares
  Poisson with NB, and the time terms within the primary family.

  **Time and random structure.** Both `k` and `log(k)` are always standardized (`k_z`, `log_k_z`), so the
  sharing-by-time coefficient is per SD of the (log) time term and the sharing main effect is the group gap at
  the mean time, not the dynamics (the interaction is the test). Four candidates g(k): sharing x `k_z`;
  sharing x `log_k_z`; sharing x `k_z` + a shared `log_k_z`; sharing x `k_z` + a shared `k_z^2`. In the last
  two the curvature is common to both groups (no sharing x log(k) or x k^2 interaction), so the sharing
  difference stays linear in time and one coefficient summarizes it. `k^2` alone is dropped (its shape is
  symmetric around the centring point), and so are variants with the interaction but no main effect (their
  coefficient is not a difference in slopes). Each candidate starts from the maximal random structure,
  `(1 | venue_name) + (1 + <t> | venue_name:article)` with `<t>` the time term the sharing effect interacts
  with (`log_k_z` for the log(k) candidate, `k_z` otherwise), because sharing varies between articles and k
  within them, so omitting the slope understates the SE of the interaction. If it fails (not converged, or
  a singular fit) the model is refitted with `(1 | venue_name/article)`. The structure used is shown in every
  table, and every candidate is also fitted with random intercepts only as a like-for-like reference (and to
  show how much the slope matters).

  **Selection and interpretation.** ML AIC (comparable across different fixed effects). The lowest AIC wins;
  candidates within 5 AIC of it (`RUNNER_UP_THRESHOLD` in nb 10) are reported as near-ties (with Akaike weights) and the first one is carried
  into the family robustness check. This replaces the earlier "simplest unless better by 2" rule. Then: the
  share of the other candidates with a significant interaction of the winner's sign (a consistency check, not
  independent evidence, since they share the data, and the winner's p ignores that it was picked from four),
  the winner's b, SE, 95% CI and p, a likelihood-ratio test of the interaction against the same model
  without it, and the per-year reading when the interaction is on linear k (`b / SD(k)`). `k + log(k)` and
  `k + k^2` nest linear k, so the shared term each adds is also tested directly with a likelihood-ratio test
  (judged on fit alone, not on the sharing coefficient). The winner is also compared with the same model
  without the interaction by likelihood-ratio test, AIC and BIC with their weights (they can disagree for a
  modest effect: with one added term AIC accepts it at chi2 > 2, BIC at chi2 > log N), and every model table
  carries Nakagawa's marginal and conditional R2 (`fit_glmm` returns them, and the BIC, in its metadata; the
  R2 is NA for the count families, where it is only an approximation and gave a conditional R2 of 1 for the
  negative binomial).

  **Robustness #1 (outcome).** The winner is refitted with `log(y + c)` for c = 0.5, 0.25, 0.1 and with the
  zeros dropped (coefficients are on different scales, so compare |t|; dropping the zeros also changes the
  estimand, conditioning on being cited), and without the last year. That year, k = 9, has only 10
  article-years (8 non-sharing, 2 sharing: the 2016 cohort); it is kept in the fit and in the figure (the
  figure has no minimum-n cutoff, its inset table of article counts shows how thin the tail is), since the reviewer asked not to
  trim the sample. **Robustness #2 (family).** The winner (and a near-tied g(k), if any) as a raw Gaussian,
  Poisson and NB, each with the same fallback. `glmer.nb` estimates theta once, for the winner with random
  intercepts (about three minutes, the only slow fit), and `fit_glmm(theta=...)` holds it fixed for the
  others, which reproduces the `glmer.nb` AIC to two decimals. AIC is compared only between Poisson and NB
  with the same g(k) and the same random structure. Count fits use the bobyqa optimizer.

  **Robustness #3 (age adjustment).** The winner refitted with a categorical publication year in place of
  `log_weeks_since_pub`, and with no age-related predictor: the sharing-by-time coefficient is the same, and
  AIC does not need an age term (see the invariants).

  **Robustness #4 (the covariates' trajectories).** The winner refitted with every covariate also interacting with time. These
  interactions are **not** part of the hypothesis or the main model, and are not interpreted; the check is only that their omission does not bias the sharing-by-time
  coefficient, since sharing articles differ from the rest in venue, preprints and age. (The notebook numbers its checks by section, #1 to #6: time,
  offset, tail, age, covariate trajectories, family.)

  Limits stated in the notebook: serial correlation within an article is not modelled, and the age term
  (cohort) plus k absorb any linear calendar-year trend into the k slope.

  **Code layout shared by nb 10 and nb 11.** `helpers/dynamics.py` holds the mechanics, each notebook keeps its
  narrative, decisions and one visible `ModelSpec` (group term, candidate g(k) terms, covariates, random
  structures): the article-year frame, `TimeScale` / `add_time_terms`, `prediction_grid`, `ModelSpec.formula`,
  `fit_with_fallback`, the comparison / effect / omnibus tables, `to_mean_citations` (the lognormal
  back-transform), and for a three-class group `add_class_dummies`, `fit_clustered_ols`, `wald_omnibus`,
  `lrt_omnibus` and `class_slopes`. The figure is `helpers.plotting.plot_citation_dynamics` (groups as data).
  `fit_glmm` also returns the fixed-effects covariance (`fixed_effects_cov`), which a contrast of coefficients
  needs, and `helpers.stats.contrasts_from_estimates` is the contrast core that `pairwise_contrasts` wraps.
- **Citation dynamics by sharing granularity is nb 11**, the nb 10 analysis on the 82 sharers with
  `(is_trial + is_fixation) * k_z` (PARTICIPANT baseline). Decided for N = 82 (23 / 26 / 33 articles, 435
  article-years, 3 to 9 years each, at most 7 article-years per class from year 8): **no model search**
  (nb 10's `k + log(k)` is carried over and not re-selected); **no venue random effect** (9 of 20 venues
  have one sharing article, as for nb 7-8's Model 1), with venue impact as a covariate; the time scale is
  nb 10's (all 234 articles), so per-SD coefficients are comparable; and a **ladder of random structures**,
  the first usable (converged, not singular) rung primary: `(1 + k_z | article)`, then `(1 | article)`, then
  pooled OLS with article-clustered SEs (CR1, t on 81 df: nb 7-8's Model 1 made valid for repeated
  measures). All three are always reported. The reported test is the 2-df omnibus (likelihood-ratio for the
  mixed rungs, Wald for all); the three pairwise slope contrasts (BH) and the class slopes are shown, not
  chased. Robustness is compact: the three rungs, offsets 0.5 and 0.1, zeros dropped, `k >= 8` dropped and a
  Poisson; no age check and no negative binomial. The expectation that the maximal structure would be
  singular at this N was wrong: it converged without a singular fit, so it is the primary rung.
- **Equivalence tests and Bayes factors (`helpers.equivalence`)** answer the reviewer's Bayesian request and replace
  "not significant" with a statement about size: a TOST says the effect is inside a smallest effect of interest, a Bayes
  factor says how much the data favour no effect over an effect. **"Not significant" is never written as
  "equivalent".** Tools: `TOSTER` (two-sample TOST), `BayesFactor` (JZS t-tests, one-sided where the test was; contingency
  tables; `lmBF`) and `bayesplay` (a coefficient from its estimate and SE), all R through `helpers/equivalence.R`; the
  odds-ratio TOST is statsmodels'; the only hand-written test is `tost_from_estimate` / `tost_coefficient` (the two one-sided
  tests from an estimate and SE, cross-validated against TOSTER and statsmodels in `tests/test_equivalence.py`).

  **Bounds, set a priori:** +-0.3 on a log outcome (a ratio of 0.74 to 1.35; `LOG_BOUND`), +-0.5 pooled SD for a continuous
  feature, an odds ratio between 1/2 and 2 for a binary one, +-7 days for the census times. The bound is a judgement, so every
  TOST row also gives the 90% interval it is dual to and `smallest bound` (the narrowest bound that interval supports). Three
  outcomes: equivalent, not equivalent (the interval lies wholly beyond a bound), inconclusive. With the SEs in this corpus (0.09
  to 0.16 on the log scale) no sharing coefficient can be shown equivalent within about +-0.25, and the notebook's 0.1 SMD
  imbalance flag can never be established at N = 82 / 152 (a 90% interval is at least +-0.23 SD wide).

  **Bayes factors:** a coefficient from (estimate, SE) under a Normal(0, 0.3) prior on the effect (the same smallest effect as the
  TOST), with half and twice that SD alongside; t-tests with the JZS Cauchy prior (scale sqrt(2)/2); omnibus class terms with
  `lmBF` on Model 1. `lmBF` with a random venue factor is **not** used: it is Monte-Carlo noisy (nb 07 Model 3: BF01 between 3.7 and 6.7
  across seeds and 10^5 to 10^6 iterations, its own error estimate between 0.05 and 0.38), whereas Model 1's error is about 1%. A
  BF for a rank test does not exist off the shelf (the rank-based latent-normal factor of van Doorn et al., 2020 has no package), so
  the nb 08 Mann-Whitney gets the one-sided JZS factor of the *t*-test on `log(imputed FWCI)`, labelled a parametric stand-in.
  Verbal labels: Lee & Wagenmakers. Where the BF is large only under a wide prior, say so: the prior is the assumption.
  **The two tools have different nulls.** A TOST's H0 is non-equivalence (the effect lies outside the bound), so a small p means
  equivalent; a BF's H0 is an exact point null (no difference, independence), so BF01 > 1 favours exact equality over some
  difference, not equivalence within the bound. They can disagree and neither is to be read as the other, which is why nb 05 reports a TOST only (a point-null BF there is
  easily read as equivalence and adds confusion beside it); where both are reported (nb 07, 08) the notebook says what each answers.

  **Where each goes.** TOST and BF: nb 07 and nb 08 (the sharing
  coefficient of Models 0-3, BF for Model 0 is n/a because of its cluster-robust SEs; nb 07's univariate null). TOST only: nb 01
  (census times, whose Mann-Whitney is significant), nb 05 (the three features not significant after FDR; their BFs were dropped,
  see above), nb 08's field-average rows for sharing vs non-sharing, nb 10's sharing
  coefficient at the average time since publication (a conditional claim, not an overall effect: the interaction is significant and
  the curves cross near that point; the null stated in the Figure 3 caption), nb 12's year-1 gap, nb 99's coefficient tables. BF only: the granularity omnibus tests
  (nb 07, 08: no TOST for an omnibus) and nb 08's Mann-Whitney (it is significant). **Decided against:** nb 05's granularity
  features (an omnibus, and 23 to 33 articles per class); nb 07/08 pairwise granularity contrasts (SE about 0.3); nb 08's class
  field-average rows (shown, all inconclusive); nb 10's interaction and robustness refits (significant); and **nb 11**, where no
  bound is both defensible and resolvable (+-0.3 per SD of k is 0.15 per year, far looser than nb 10's -0.043 per year; a bound
  anchored on nb 10's effect is tighter than the +-0.14 intervals) and a BIC-approximation BF (unit-information prior) would be
  near-decisive for the null at 2 df, against the notebook's own wording ("cannot tell the classes apart, which is not evidence that
  they are equal"). nb 02, 03, 04, 06 and 09 make no inferential null claim. The continuous feature in nb 05 uses Welch's TOST
  with the Wilcoxon p beside it: the rank-based interval collapses on tied data (the log of a count).
- **FWCI is the declared primary endpoint**, as it was in v1. The other two citation DVs are
  secondary operationalizations. No multiplicity correction across the three: they are near
  functions of the same counts, so the effective number of tests is close to one. BH still
  applies within the nb 05 covariate table, where the tests really are distinct.
- **FWCI excludes age from its model**, since OpenAlex normalizes it by field, year, and
  document type. Venue is *not* baked in, so report both the unadjusted and the venue-adjusted
  model. Whether venue is a mediator or a confounder is not identified here, so the pair brackets
  the estimate and the difference between them is **not** read as mechanism (see the nb 07 venue
  decision above for the full argument). In nb 08 the
  unadjusted one is Model 0: OLS with no venue term and standard errors clustered by venue (CR1, t on
  G - 1 = 21 df, since there are only 22 venues). A venue-free model cannot absorb the within-venue
  correlation (ICC about 0.08, about 10 articles per venue, design effect about 1.7) through a random
  effect, because a random intercept also conditions on venue and so is not venue-free.
- **Superseded v1 analyses stay in the notebooks**, clearly marked as superseded, so the
  published results remain reproducible. They do not appear in the revised manuscript.

Still open:

- **The Bayes factors need a sentence on the prior** in the Methods (Normal(0, 0.3) on the log scale for coefficients, JZS
  Cauchy for the t-tests), and the manuscript has to carry the result as it stands: the evidence for exactly no effect is
  anecdotal under that prior (see the invariants), while the data exclude effects beyond about 35% for citation counts. Draft
  Methods sentence: *Bayes factors for the sharing coefficient were computed from the coefficient and its standard error (a normal
  likelihood, and a t on the cluster degrees of freedom for the cluster-robust model), with H0 an effect of exactly zero and H1 a
  normal prior centred at zero with an SD of 0.3 on the log scale (the smallest effect of interest), repeated at other SDs (0.15 to
  0.6) to show the dependence on the prior (Dienes & Mclatchie, 2018; bayesplay 0.9.3); the one-sided univariate comparison used the
  default JZS Bayes factor (a Cauchy prior of scale sqrt(2)/2; Rouder et al., 2009; BayesFactor 0.9.12-4.8). We report BF01 with the
  verbal labels of Lee and Wagenmakers (2013).*
- **Why time is binned annually.** Worth one sentence in the manuscript, since the reviewer's page-6
  comment suggests expressing things in weeks: OpenAlex serves `counts_by_year`, so annual is the
  finest resolution the source supports. (The granularity version of the dynamics analysis is nb 11.)

## For the discussion

Points that belong in the Discussion rather than the Results, parked here so they are not
rediscovered or lost. Nothing here is written yet.

- **The venue mechanism, and the venue-free estimates.** Results report only Model 3, the most
  conservative specification, which keeps that section short and avoids specifying four models in
  the Methods. The venue-free estimates belong here instead, in a paragraph on what venue is doing:
  `b = 0.19, p = 0.050` for citation counts (nb 07) and `b = 0.22, p = 0.072` for FWCI (nb 08), against
  `0.09` and `0.12` once venue is adjusted for. Adjusting for venue cuts the estimate by roughly 52%
  and 47% respectively, and neither end of that range is significant (Model 0 for citations only just).

  The paragraph's job is to lay out the two readings without picking one, since this corpus cannot
  settle the direction (see the nb 07 venue decision above). Either higher-impact journals *require*
  sharing through their data policies, making venue a confounder, or sharing *leads to* publication
  in higher-impact venues, making it a mediator. The 0% to 82% spread in venue sharing rates favours
  the policy reading, but it is suggestive, not decisive. Say that the conclusion holds either way.

- **Each group against the field average, which only FWCI supports.** `log(FWCI) = 0` is exactly the
  field average, and nb 08 uses plain `log`, not `log1p`, so that reference survives the transform.
  It is the one absolute benchmark in the paper, and the contrast between groups throws it away.
  Unadjusted, non-sharers sit *below* field average at a geometric mean of 0.814 (95% CI 0.691 to
  0.958, p = 0.014) and sharers sit *at* it, 1.073 (0.848 to 1.358, p = 0.55). Adjusted (Model 3
  marginal means at covariate means) neither differs from 1: 0.861 (0.690 to 1.075, p = 0.19) and
  0.971 (0.737 to 1.278, p = 0.83). That asymmetry is the same story the rest of the paper tells,
  with the apparent FWCI advantage being covariate structure rather than sharing. The code is the
  last cells of nb 08's sharing vs. non-sharing section (`field_average`): the unadjusted rows are
  one-sample *t*-tests of `log(Imputed FWCI)` against 0, the adjusted rows Wald tests (z) of Model
  3's prediction for each group with every covariate at its mean. All of these numbers were
  re-derived from a fresh run of that table. The table also carries a TOST within +-0.3 (a ratio of 0.74 to 1.35): sharers sit at the
  field average within that margin unadjusted (p = 0.028), non-sharers only without the imputed zeros (p = 0.035), and after
  adjustment only the sharing row is (p = 0.027; non-sharers 0.092).

  Two caveats, both of which have to be stated if this is used. The five imputed FWCI zeros sit at
  log -2.3 to -3.0 against a median log-FWCI of -0.02 (about 0), so each is worth about three articles'
  deviation, and they pull a test against a fixed reference in a way they do not pull a
  between-group contrast, where they partly cancel: dropping them moves non-sharers from 0.814 to
  0.855 and p from 0.014 to 0.050. And "field average" is OpenAlex's field assignment, which is
  coarse, so sitting below it may reflect which journals the corpus samples. It is a descriptive
  fact about this corpus, not an inference about sharing, and should be worded that way.

  By granularity nothing differs from 1 after correction (unadjusted 1.128 / 0.753 /
  1.370 for participant / trial / fixation, adjusted 0.885 / 0.842 / 1.486, nothing surviving FDR,
  fixation closest at p = 0.037 adjusted, 0.112 after FDR). Adjusted here is the granularity models' Model 1 (OLS), as
  everywhere in the granularity analyses. Trial's apparent dip is largely its two imputed zeros:
  excluding them moves it from 0.753 to 0.915. At N = 23 to 33 the intervals span roughly 0.5 to 2.0
  on the FWCI scale, so the honest statement is that the data cannot locate any class relative to
  the field, not that the classes match it. The granularity numbers are the last cells of nb 08's
  sharing granularity section (`gran_field_average`, the same functions, with Benjamini-Hochberg across the
  three classes within each block: the smallest adjusted p_FDR is 0.112).

- **Robustness, with a pointer to the code.** One sentence that the findings hold across model
  specifications (with and without venue, as fixed effect, as random intercept, or both) and across
  distribution families, referencing the GitHub repository. The specification range is what makes
  this defensible, so it is worth stating even though the Results report a single model.

- **Why time is binned annually (nb 10).** The reviewer's page-6 comment asks whether things could
  be expressed in weeks. OpenAlex serves `counts_by_year`, so annual is the finest resolution the
  source supports. One sentence, or the comment reads as unaddressed.

- **Journal impact is a current value applied retrospectively.** OpenAlex serves no historical
  journal metrics, so two-year mean citedness is today's value attached to articles published up to
  nine years earlier. This is already in "Conventions" as a repo note; it needs to reach the
  manuscript text wherever the feature is used.

## Environment

Use the project venv — the system Python does not have the required packages:

```bash
./.venv/Scripts/python.exe
```

Python 3.14. Python dependencies are in `python_requirements.txt` (pinned to the versions the analyses were run with) and the R
ones in `r_requirements.txt` (R 4.5.2; pinned to the minor version, so newer patch releases are allowed, with the version the
reported results were produced with in a comment); keep both in step when a package is added or upgraded.

**R** (4.5.2) is used only for the mixed models `statsmodels` cannot fit (Poisson and negative-binomial
LMEs in nb 10, and the Gaussian one they are compared with), through `lme4`. The package library is `C:\Users\nirjo\R_library\4.5`, and `R_LIBS_USER`
must point at it (`helpers.config.R_LIBRARY_DIR` does, unless the variable is already set). It holds
`lme4` 2.0, `lmerTest`, `performance` and `jsonlite`, and, for `helpers.equivalence`, `TOSTER` 0.8, `BayesFactor` 0.9
and `bayesplay` 0.9 (run by `helpers/equivalence.R` through the same JSON bridge). `glmmTMB`, `broom.mixed`, `emmeans`,
`DHARMa` and `car` are not used by the code. `Rscript` is `C:\Program Files\R\R-4.5.2\bin\Rscript.exe`. Models are fitted by
`helpers.r_models.fit_glmm()`, which runs `helpers/fit_glmm.R` as a subprocess and reads the results back as
JSON: there is no `rpy2` in the venv, and none should be added.

**Run notebooks with `analysis/` as the working directory.** The Jupyter kernel puts the
notebook's own directory first on `sys.path`, which is the whole reason `from helpers
import ...` resolves with no path setup in the notebooks. Note this puts `analysis/` on
the path, not the project root, so `from analysis.helpers import ...` does *not* work.

That is not a style preference, it is the only arrangement that works. `helpers/` imports itself
absolutely (`from helpers.config import ...`), so `analysis/` has to be on the path; adding the
project root as well is what the `analysis.`-prefixed form would require, and depending on both
means the notebooks only run where something injects both. They had drifted to that form and
failed on the first cell from a plain kernel, in PyCharm as well as headless. Keep every notebook
import relative to `analysis/`.

To execute notebooks in batch, run this from `analysis/` with the project venv's interpreter
(spell out the absolute path to it; `analysis/` sits at a different depth in a worktree than in
the main checkout, so a relative path is not portable between them):

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 02_feature_descriptives.ipynb
```

Order does not matter, since each notebook runs standalone from a cold kernel. One caveat:
notebooks 07, 08 and 10 end their live analysis with a deliberate `1/0` guard cell, above the
superseded v1 tail, so a batch run of them stops there with a `ZeroDivisionError` (everything above
the guard is the current analysis; pass `--allow-errors` to run past it, or drop the guard cell). Every
live `fig.show()` sits behind `if False:`, so no browser tab opens; the unconditional ones are all in
the superseded tails below the guard. Only if the guard is dropped do those open a tab per figure
(the renderer is `"browser"`), and then an unattended run needs a `sitecustomize.py` that no-ops
`webbrowser.open` on `PYTHONPATH` rather than editing the notebooks.

Figure exports are individually gated behind `if False:` blocks calling `save_figure()`; flip the one figure you want to re-export.

**Tests** run from the project root with the venv's interpreter: `./.venv/Scripts/python.exe -m pytest tests -q`. The 28 tests that
start R subprocesses (`test_r_models.py` and the R-backed classes of `test_equivalence.py`) carry the `slow` marker, registered in
`tests/conftest.py`: they take about 10 minutes in the main checkout (each R call loads its packages), against seconds for the rest,
so `-m "not slow"` is the quick check while editing and the full run is for before a merge. They skip themselves when Rscript or a
package is missing.

**`data_store/Godwin_2025_metadata.csv` is a frozen OpenAlex snapshot and is tracked in git.** Every
reported number depends on it. The current snapshot was queried on **2026-09-02** (the manuscript
should state this date, since a later query can return different counts).
`prepare_data._load_or_fetch_metadata()` will silently re-query
OpenAlex and write a *new* snapshot if the file is missing, so `helpers.dataset` refuses to run
without it rather than regenerating it. If it is ever lost, restore it from a backup or another
checkout — do not let it rebuild. (`Godwin_2025_metadata.backup.csv` sits in the same directory,
so a wholesale `data_store/` delete would take the backup with it.)

Analysis code does not need API credentials: `helpers.dataset` imports the acquisition layer
lazily, so a warm cache runs with no `_api_secrets.py` present at all.

That invariant holds for the whole repo, including notebook 01 and `tests/test_corpus.py`, which
both reach `prepare_data` and through it `fetch_metadata`. What keeps it true is that
`fetch_metadata` does **not** import `_api_secrets` at module scope. Credentials are loaded, and
`pyalex` configured, by `_configure_api()` on first network use. It is called from the three entry
points (`fetch_all_metadata`, `fetch_single_metadata`, `fetch_covariates_by_id`), which is
sufficient because every other network helper in that module is reachable only through them.

Adding a module-scope `from _api_secrets import ...` back, or a new network entry point that does
not call `_configure_api()` first, breaks this. In the second case `pyalex` would run unconfigured
rather than failing loudly, so a new entry point must call it.

## Sample construction

Check any pipeline change against these counts:

- 251 records after dropping those without a valid title or link
- 11 OpenAlex queries fail, 6 more return duplicate DOIs
- **N = 234** analytic sample
- Groups: `NONE` = 152, `FIX` = 33, `TRIAL` = 26, `PPT` = 23 (sharing total = 82; 85 share data or any other material)

No test pins these counts: tests never read the real data (`tests/test_corpus.py` checks the exclusion rules on a stubbed corpus), so compare
them with what `load_or_build(rebuild=True)` and nb 02 print.

Articles that shared at more than one level are classified at the **finest** granularity
available (fixation > trial > participant), so the groups never double-count.

**The "6" above is not the full duplicate-DOI count - do not read it as "6 of 8 duplicates make
the sample."** `duplicate_records_diagnostic.find_duplicate_doi_records()` finds 8 duplicate-DOI
pairs across the full 525-record corpus (the first 8 keys of `prepare_data._SHARING_CORRECTIONS`), and **all 8** have their surviving copy in the N=234 sample, confirmed for both the
June 30 and the current snapshot. The exclusion cascade's own dedup step only catches 6 of them,
because it runs *after* the topic/year/retraction filters: for 6 pairs both copies pass those
filters and reach the dedup step, which drops one; for the other 2 pairs
(`10.1177/1747021820919351`, `10.3758/s13423-021-01920-1`) only one copy ever reaches that step,
its sibling having already failed topic/year/retraction for unrelated reasons - so the cascade
never "sees" a duplicate there, even though the wider diagnostic correctly does.

**Those 8 are only the pairs whose copies both resolved in OpenAlex; five more involve one of the 11 failed
lookups** (marked †, ‡ and § in the README: ‡ the two whose sample copy is coded NONE against FIXATION on the other copy, § the one with no copy in the sample). Four are in the sample through their other copy (`10.1167/jov.20.7.8`,
`10.1037/xhp0000618`, `10.1167/18.13.11`, `10.1016/j.cognition.2021.104935`); `10.1167/17.12.8` is not, since
its resolved copy is miscoded as not human research (and it cannot go into `_SHARING_CORRECTIONS`, whose guard raises
on a DOI absent from the sample). The four are pinned in `_SHARING_CORRECTIONS` to FIXATION, checked against their OSF
projects (`xhp0000618`: raw gaze plus preprocessed gaze files; `18.13.11`: fixation reports for all three experiments):
two keep their class, and `xhp0000618` and `18.13.11` move from NONE to FIXATION. Nothing else from the hand-recovered
records enters the analysis. `_correct_sharing_class` recomputes `is_sharing_data` after the corrections, since it is
derived from the class (it was computed before them, which mattered only once a correction changed whether an article
shares).

**Both known data-integrity problems are written up in `data_store/README.md`, under "Data Integrity", and
that is the reference copy.** It lists the 13 duplicate pairs one row each (both source rows, DOI, title,
authors, the two sharing codes and which copy survived), and the 11 records that failed the OpenAlex lookup
with their hand-recovered DOIs and titles. Keep it in step with any change here.

**The 11 failed lookups are not a neutral technical loss.** Every one of them has no title and no authors in
Godwin et al.'s sheet, only a link, so the title fallback could not run either; 9 failed because the
publisher blocked the URL and 2 got a 404 from OpenAlex (one DOI carries a trailing period that `DOI_PATTERN`
captures, the other a `v1` version suffix). But Godwin et al. audited all 11 and found an OSF link for each:
**10 of the 11 shared data** (8 FIXATION, 2 TRIAL) and the 11th shared materials, an experiment and a
codebook but no data. Of the 9 that are genuine journal articles, 4 are already in the sample; adding the other 5 would take N from 234 to 239, sharing from 82 to 86 and FIXATION from 33 to 35. They are **not** recovered: the pipeline is unchanged and the README table
exists so the loss is visible. Two of the 11 need more than a corrected DOI, and neither should be added as
it stands: `10.1037/xap0000235` is a correction notice whose codes belong to the underlying study
`10.1037/xap0000155` (absent from the corpus), and `10.1101/2021.02.05.429946` is a bioRxiv preprint,
excluded from further analyses. If the sample is ever rebuilt, this is the decision to re-argue first, and
the Methods sentence "11 queries were unsuccessful" understates it in the meantime.

## Conventions that should not change silently

Each of these is a deliberate choice defended in the manuscript. Changing one means
changing the text too.

- **Article age** is weeks since the OpenAlex `publication_date`, not Godwin et al.'s
  categorical "Year Published" field — online-first appearance precedes issue publication.
  Ten articles that OpenAlex dates to 2016 are **deliberately retained** for consistency
  with the original curation.
- **FWCI** is the primary impact metric, preferred over the h-index (which is confounded by
  total output and career length). The five articles with FWCI = 0 are imputed per
  Dengler (2024) — half the minimum non-zero FWCI in the same year — via
  `helpers.dataset.fwci_with_zeros_imputed()`, then log-transformed. That imputation is applied
  at analysis time, on already-loaded data, and deliberately never baked into the parquet cache.
- **Transformations**: `log(citations + 1)`, `log(weeks)`, `log(n_authors)` (skew 1.39 → 0.14).
  Venue two-year mean citedness stays on its native scale; logging over-corrects it
  (skew 0.38 → -0.98).
- **Venue attribution**: OpenAlex's primary location for `10.16910/jemr.10.1.5` is the PubMed repository,
  so `prepare_data._VENUE_CORRECTIONS` reassigns it to *Journal of Eye Movement Research* and copies that
  journal's name, ID and metrics from its other articles in the snapshot (22 venues; the raw CSV still says
  PubMed). Check new snapshots for other repositories listed as venues.
- **Journal impact** uses OpenAlex "two-year mean citedness" as a JIF proxy, since the
  official JIF is proprietary to Clarivate. OpenAlex serves no historical journal metrics,
  so these are *current* values, not values as of each article's publication — that caveat
  belongs in the text whenever this feature is used.
- **Preprint detection** is a three-stage cascade: OpenAlex venues (28) → CrossRef
  (+11 not already found) → repository search (+8) = 47 total (20.1%). A candidate is
  accepted only when title similarity is high, first *and* last author match exactly, and
  the preprint year is at or before the publication year.
- **Figure annotations** (nb 09): the sharing coefficient is `b` (unstandardized, on the log scale), not `beta`,
  from Model 3, written `b=0.09, p=0.494` (leading zero, deliberately not APA). Both outcomes are plotted on
  the scale the models are fitted on, `log(1 + citations)` and `log(imputed FWCI)`, with tick labels in the
  original units; colors come from `CLASS_COLORS`. The one exception is the supplementary granularity
  figure, whose bars show raw means +/- SEM (citations through 2025, and FWCI with a line at 1, the field
  average): its caption has to say the omnibus tests were fitted on the log scale.
- **Statistics**: alpha = 0.05. **Univariate tests of the sharing hypothesis are one-sided** (nb 07, 08, 12, and their
  Bayes factors); **every regression coefficient is tested two-sided**, the sharing one included, and so are the covariate
  comparisons in nb 05 and the census-time check in nb 01. Multiplicity is handled with Benjamini-Hochberg FDR.
- **Feature matrix**: `build_feature_matrix()` also carries `Venue Name` (a string), the grouping
  factor for the mixed-effects models in nb 07. It is not a predictor, so any loop or correlation over
  the matrix's columns must exclude it, along with `Sharing Class` where relevant.
- **Collinearity** is currently clean and should stay so: max pairwise r = 0.30,
  max VIF = 1.2 across the seven predictors.

## Result invariants

If a refactor moves any of these, it is a regression until proven otherwise.

- **FWCI**: sharing > non-sharing, one-sided Mann-Whitney p = 0.02, medians 1.22 vs 0.90.
  Effect is small (r_rb = 0.16, CLES = 0.58). The Mann-Whitney test ignores venue clustering, and the
  multivariable models on `log(imputed FWCI)` (nb 08) are all null: the sharing coefficient is
  b = 0.225 (cluster-robust p = 0.072) with no venue term (Model 0), 0.155 (p = 0.30) with venue impact
  (Model 1), 0.162 (p = 0.30) with a venue random intercept (Model 2), and 0.120 (p = 0.43) with both
  (Model 3). Adjusting for venue about halves the estimate; that is consistent with venue as a
  mediator but equally with venue as a confounder, so it is reported as a bracket and not as a
  decomposition. The models explain little: marginal R^2 0.06 (Model 0) to 0.09 (Model 3), venue
  ICC about 0.08.
- **Multivariable citation models (nb 07)**: the sharing coefficient is not significant in any of the four,
  though Model 0 sits on the line: b = 0.187 (cluster-robust p = 0.050, 95% CI -0.0002 to 0.375) with no venue
  term (Model 0), then 0.134 (p = 0.29), 0.127 (p = 0.34) and 0.089 (p = 0.49) for Models 1-3, so adjusting
  for venue cuts the estimate by about 52%. In Model 3, venue impact is significant (b = 0.162, p = 0.023) and
  log age dominates (b = 1.13, p < 0.001). The univariate one-sided t-test on `log(1 + citations)` is also null
  (t = 0.76, p = 0.22, d = 0.11).
- **Age-adjusted residuals** (v1, superseded, nb 07; the published numbers with 80 sharers, not re-run): sharers accrue ~17.8% more citations, but only marginally
  (t(232) = 1.38, p = 0.085, d = 0.19).
- **Citation dynamics, main analysis (nb 10)**: Gaussian on `log(1 + citations)`, all four candidates
  converged with the full random structure, none singular. AIC: `k + log(k)` 2370.4 (Akaike weight 0.99),
  `k + k^2` +10.7, `log(k)` +15.2, `k` +20.3: a clear winner, no near-ties. Likelihood-ratio tests of the
  shared term against linear `k`: `log_k_z` chi2 = 22.3 (p = 2e-6), `k_z^2` chi2 = 11.5 (p = 0.0007). With
  random intercepts only the AICs are 2391.1, 2401.0, 2406.7 (`k`) and 2407.4 (`log(k)`) (the slope helps by
  16.0 to 21.8 AIC). Winner `k + log(k)` (venue variance 0.024, article intercept 0.294, article slope on k_z
  0.020 with intercept-slope correlation 0.31, residual 0.215): the `is_sharing_data:k_z` coefficient is
  b = -0.088 per SD of k (SE 0.039, 95% CI -0.165 to -0.011, p = 0.026; likelihood-ratio test chi2 = 4.9,
  p = 0.027), which is b = -0.043 per year (SD of k = 2.03) or about -4.2% per year in the yearly citations
  of `1 + citations`. Age (`log_weeks_since_pub`) is not significant (b = 0.15, p = 0.29), nor is the sharing
  main effect at the mean k (b = 0.05, p = 0.61). Against the same model without the interaction, the
  winner wins on AIC by 2.9 (weight 0.81) but loses on BIC by 2.3 (weight 0.76): modest evidence either
  way. Marginal R2 is 0.070 with the interaction and 0.072 without it (conditional R2 0.639 with it), so
  the interaction explains essentially no extra variance. Agreement across the candidates: all four negative,
  three significant (`k + k^2` p = 0.033, `log(k)` p = 0.044) and linear `k` not (b = -0.073 per SD, p = 0.060). With
  random intercepts only all four are significant (p = 0.004 to 0.013) and the SE is about 18% smaller
  (0.032 vs. 0.039), which is what the slope corrects. **This is no longer an effect that is significant in
  every refit** (2 of 3 other candidates, 2 of 4 other outcomes, 2 of 2 other age adjustments, 2 of 3 other families, and not with the covariates' trajectories, see below), which was
  the author's rule for reporting it as significant, so how to report it is for the author to revisit; it is
  also a small effect (about -4.2% per year, and no gain in marginal R2), which the text should not inflate. The figure shows predicted mean citations per year for a typical article (with the raw observed means as open markers: circles for sharing, squares for non-sharing; the predictions are filled,
  `SHOW_OBSERVED_MEANS`; they are unadjusted, the curves are adjusted), back-transformed
  from `log(1 + y)` as `exp(prediction + variance / 2) - 1` with the model's total random variance (the
  lognormal correction; without it the curves are geometric means, about 1 citation too low). Over k = 1 to
  9: sharing 3.32, 3.71, 3.68, 3.50, 3.25, 2.98, 2.71, 2.45, 2.21 and non-sharing 2.67, 3.18, 3.34, 3.35,
  3.30, 3.20, 3.09, 2.98, 2.86. For the observed articles' own covariates the predicted mean over all article-years is 3.31
  against an observed 3.34. On the geometric-mean scale the same curves are 2.35, 2.65, 2.61, 2.43, 2.19, 1.92,
  1.66, 1.40, 1.16 (sharing) and 1.85, 2.24, 2.34, 2.32, 2.22, 2.09, 1.93, 1.76, 1.59 (non-sharing).
- **Citation dynamics, robustness (nb 10)**: same sign everywhere, significant in most refits but not all.
  Offsets (|t|, against 2.25 for `+ 1`): `log(y + 0.5)` b = -0.110 (2.19, p = 0.030), `+ 0.25` b = -0.131
  (2.10, p = 0.037), `+ 0.1` b = -0.157 (1.97, p = 0.051), zeros dropped (N = 1117) b = -0.095 (1.95,
  p = 0.053); the last two are not significant. Without k = 9: b = -0.092 per SD (p = 0.021), the same as with it.
  Age adjustment (winner refits): categorical publication year b = -0.087 (p = 0.029, AIC 2378.3), no age
  predictor b = -0.088 (p = 0.027, AIC 2369.5), against -0.088 (p = 0.026, AIC 2370.4) with
  `log_weeks_since_pub`: the interaction does not depend on the age term, and AIC does not favour either
  age term. Covariates' trajectories (every covariate x `k_z` added; full structure, converged): b = -0.083 (SE 0.043, p = 0.053, AIC 2377.8), so the
  estimate keeps 94% of its size but is not significant; the six terms do not improve the fit (chi2(6) = 4.5, p = 0.60). Families (winner): raw-count Gaussian b = -0.33 citations per SD (SE 0.21, p = 0.11, not
  significant), Poisson rate ratio 0.872 per SD (p = 0.025, AIC 5506.9, full structure). The negative binomial
  with theta fixed at its random-intercept estimate did **not** converge (or was singular) with the full
  structure and fell back to random intercepts (rate ratio 0.878, p = 0.0019, AIC 5552.9): that p is not
  comparable (its SE is 0.042 against 0.061 for the Poisson, the understatement the random slope exists to
  remove), and its AIC is not comparable with the Poisson's. The Poisson overdispersion ratio is 0.75 with
  the full structure (the family cell prints it before the AIC comparison, which is skipped when the
  structures differ), i.e. no overdispersion once the random slope is in; it was 1.05 with random intercepts
  in an earlier run, where NB beat Poisson on AIC (5574.3 vs. 5636.7).
- **Citation dynamics** (v1, superseded, nb 10; the published numbers, not re-run): significant cumulative advantage in Years 1-4, marginal in 5-7,
  null by Year 8. Citation *velocity* differs only in Year 1 — read as early visibility
  rather than a sustained rate difference. Attrition caveat: N = 234 at Year 1 falls to
  84 by Year 7, with only 19 sharers left.
- **Granularity never matters**: null for FWCI (H = 3.73, p = 0.15), for residuals
  (H = 2.00, p = 0.37; v1, as published with 80 sharers), in every post-publication year (v1, likewise), in the
  nb 07 multivariable models (omnibus Wald p = 0.26, 0.32, 0.46, 0.37 for Models 0-3), and in the nb 08 FWCI
  models on the 82 sharers (omnibus Wald p = 0.24, 0.097, 0.19, 0.11 for Models 0-3). In both notebooks the venue
  variance of the mixed granularity models is small (ICC 0.03 to 0.04 in nb 07; 0.04 and 0.01 in nb 08), so they are
  effectively Model 1.
- **Granularity does not matter for the citation dynamics either (nb 11)**: all three rungs are usable and
  agree. The class-by-time omnibus (2 df) is null with `(1 + k_z | article)` (primary; Wald chi2 = 2.29,
  p = 0.32; likelihood-ratio chi2 = 2.28, p = 0.32; R2 marginal 0.088, conditional 0.654; article intercept
  variance 0.356, slope variance 0.021, correlation 0.65, residual 0.221), with `(1 | article)` (p = 0.34, LRT
  and Wald alike), and with pooled OLS with article-clustered SEs (F(2) = 0.35, p = 0.71). Slope differences
  from PARTICIPANT, per SD of k: TRIAL +0.134 (SE 0.091, p = 0.14), FIXATION +0.038 (SE 0.079, p = 0.63);
  FIXATION - TRIAL -0.096 (p = 0.25); none survives BH (smallest 0.37). Each class's own linear-time slope
  per SD of k: PARTICIPANT -0.254 (95% CI -0.463 to -0.045), TRIAL -0.120 (-0.348 to 0.108), FIXATION -0.216
  (-0.410 to -0.022), i.e. -0.125, -0.059 and -0.106 per year: the intervals overlap widely, so the data
  cannot tell the classes apart, which is not evidence that they are equal. Robustness (Wald omnibus p):
  `log(y + 0.5)` 0.22, `+ 0.1` 0.10, zeros dropped 0.90, `k >= 8` dropped 0.31, Poisson 0.59.
- **Equivalence and Bayes factors** (bounds and priors in the decisions above; the BFs under the Normal(0, 0.3) prior unless
  stated). *nb 01:* sharing articles are censused 1.5 days later (Welch 90% CI 0.78 to 2.28), equivalent within +-7 days, p = 4e-26.
  *nb 05:* log(number of authors) is equivalent within +-0.5 SD (difference -0.026 log units, 90% CI -0.12 to 0.07, Welch p = 0.0008,
  FDR 0.0024, Wilcoxon p = 0.006); U.S. authorship is inconclusive (OR 0.75, 90% CI 0.48 to 1.19, TOST p = 0.070, FDR
  0.105); open access is inconclusive: equivalence cannot be established (OR 2.00, 90% CI 0.96 to 3.82, p = 0.46, smallest bound 3.8).
  *nb 07:* the unadjusted difference is 0.097 (90% CI -0.11 to 0.31), inconclusive within +-0.3 (p = 0.056), one-sided JZS BF01 = 3.2. The
  sharing coefficient, +-0.3: Model 0 [0.032, 0.342] p = 0.112 inconclusive, Model 1 [-0.074, 0.342] p = 0.094 inconclusive,
  Model 2 [-0.090, 0.343] p = 0.094 inconclusive, Model 3 [-0.125, 0.303] p = 0.052 inconclusive (knife-edge); BF01 0.53, 1.60, 1.69,
  2.07 (anecdotal, and Model 0 favours an effect), 0.44 to 1.34 at SD 0.15 and 0.89 to 3.8 at SD 0.6; granularity omnibus `lmBF`
  BF01 = 3.3 (error 0.9%). *nb 08:* the FWCI sharing coefficient is inconclusive in all four models (90% upper limits 0.43, 0.40,
  0.42, 0.37; TOST p 0.27, 0.17, 0.19, 0.12), BF01 0.61, 1.46, 1.42, 1.73 (0.56 to 1.2 at SD 0.15, 0.96 to 3.0 at SD 0.6); the
  Mann-Whitney's one-sided JZS BF10 = 1.70 (1.29 and 0.95 at the wider scales; the *t*-test on the log scale has one-sided
  p = 0.026), i.e. **anecdotal evidence for an advantage at best, not "support"**; against
  the field average (+-0.3): sharing articles are equivalent unadjusted (p = 0.028), non-sharing ones only without the imputed zeros
  (p = 0.035), sharing articles also after adjustment (p = 0.027), every other row, including all
  nine class rows, is inconclusive; granularity omnibus BF01 = 1.3 (error 3.3%). *nb 10:* at
  the average time since publication the groups are equivalent within +-0.3 (0.048, 90% CI -0.10 to 0.20, p = 0.003); say it that way
  ("no difference at the average year, while the trajectories diverge"), also in the Figure 3 caption, not as "no effect of sharing". *nb 99:* citations, Model 0
  is inconclusive with the venue (p = 0.112), last-author (0.199) and two-way (0.130) clustering; ML Model 3 is
  inconclusive with the venue (0.052), venue + last-author (0.063) and last-author-only (0.105) intercepts; every
  FWCI row is inconclusive (0.121 to 0.31). Reading: for citation counts the data exclude effects beyond about 35% (Model 3) to 41%
  (Model 0), but favour exactly no effect only anecdotally; for FWCI they cannot exclude an advantage of up to about 45% (Model 3)
  to 54% (Model 0).
- **No significant early citation advantage survives adjustment (nb 12)**. Whether any of this reaches the manuscript is **still
  open**: it was not in the analysis plan and both adjusted results are null, so the current intention is one Discussion sentence
  beside the Colavizza citation (the two adjusted estimates with their intervals, pointing at the repository), not a
  Results subsection. Prompted by Colavizza et al.
  (2020), who report about 25% more citations for a data availability statement linking a repository, over a three-year
  window anchored on the publication *month*. That estimand is not reproducible here (OpenAlex serves `counts_by_year`, so
  the calendar year is the floor, and year 0 is then a partial year of varying length), so the section asks the two questions
  the result raises rather than chasing the number. **Year 1:** unadjusted Mann-Whitney one-sided p = 0.002 (two-sided
  0.004, rank-biserial 0.22, CLES 0.61, means 3.63 vs 2.41, medians 2.5 vs 2.0, so much of it is the upper tail); adjusted
  (nb 10's winner, the gap at k = 1) b = 0.162 on log(1 + y), 95% CI -0.026 to 0.350, ratio 1.18, p = 0.090, and inconclusive
  within +-0.3 (TOST p = 0.075, 90% interval up to 0.32), i.e. an advantage up to about 38% is not excluded. On the count scale the same contrast is
  3.32 vs 2.67 citations, ratio 1.24 (the two ratios differ because one compares geometric means of 1 + y and the other
  back-transformed means). **Years 1 to 3 cumulative:** unadjusted p = 0.007 (two-sided 0.015, CLES 0.60, means 12.3 vs
  9.0); adjusted 10.71 vs 9.19 predicted citations, difference +1.51 (95% CI -0.85 to +3.88, p = 0.21), ratio 1.165 (95% CI 0.92 to 1.47, on the log ratio; both with a
  delta-method SE with the variance components held fixed, so slightly optimistic). Pooling the three years dilutes rather
  than strengthens, which is the significant sharing-by-time interaction restated. The predicted non-sharing total (9.19)
  sits on the observed mean (9.02), so the back-transform is calibrated; the sharing one (10.71 against an observed 12.31)
  is the adjustment. Colavizza's 25% falls inside both adjusted intervals, so these data neither reproduce nor exclude it.
- **Covariate comparison**: sharers publish in higher-impact venues, have 4.58x the odds of a
  preprint (an odds ratio, not a ratio of probabilities: 36.6% vs. 11.2%, i.e. 3.3x), and are more recent. Author count does not differ and is equivalent within +-0.5 SD;
  U.S. authorship does not differ significantly but equivalence is inconclusive; open-access status does not differ
  significantly after FDR either (p_FDR = 0.152), but equivalence cannot be established (sharers 90% open access vs 82%, OR 2.0), so
  "no difference in open access" is **not** supported.
- Covariate prevalence: preprint 47 (20.1%), U.S. author 99 (42.3%), open access 199 (85.0%).
