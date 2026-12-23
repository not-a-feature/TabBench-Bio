# Clinical extension

Nine classification tasks and three regression tasks contribute 7,701 rows to the registry. A row is an
eligible observation in one task. The total makes no claim about unique people
across studies. Each task has one original modality and a second label,
**Clinical**. Use `--include-data-type Clinical` with `tabbench-bio run` to select
all twelve or `--exclude-data-type Clinical` to omit them. Explicit dataset lists
still constrain the selection.

Excluding Clinical leaves 45 tasks. [AML-Cytarabine](#ex-vivo-cytarabine-sensitivity)
retains its Gene Expression modality and measures drug sensitivity ex vivo. See the
[complete roster](datasets.md) for all 57 tasks and their split units.
CheckMate 025 renal cancer survival (`Clinical-RCC-OS24m`) is retired.
The registry retains its disabled entry for interpreting older results.
Use the 3.2.0 checkout and its frozen splits to replay that release.
We retired `MGYS00005380` because
all 250 distinct samples from its 63 participants also occur in `MGYS00001056`.
The retained task covers three body sites. To replay the original 46 datasets,
point `TABBENCH_BIO_DATASETS` at the registry JSON from `54ecf23` and reuse
the original cell configurations, source versions, split manifest and model
environments.

The CLI filters match the registry's exact data types, plus the Clinical tag.
The site groups some types under a broader display name. For example, the CLI filter
`Molecular properties` selects only the dataset with that curated type.
The dashboard also includes fingerprint datasets in that category.

The clinical sampling retries and training-constant filter apply only to the
cohort loaders. Including all 57 tasks changes the pool for aggregate rankings
even when every original fold score is identical. Compare the same roster for
overall or per-modality Elo. Match hardware, thread counts and software
versions as well. A tied nearest-neighbour distance, for example, can change
which sample KNN uses on different machines.

The Clinical filter identifies this curated extension. Other benchmark datasets
may also have medical endpoints. The overall ranking and chart legend count
each task once. The chart has a separate Clinical bar. A clinical dataset
contributes to that bar and its regular modality. The bars and modality
rankings overlap, so their counts cannot be added.
The existing **Other** category covers hospital records, mass spectrometry
and plasma proteomics, including the Olink panel used for preterm birth.

## What each split tests

Widths below are numeric columns before training-fold filtering and the grid cap.
Binary counts refer to the positive class. The five outer folds hold out each
row once. A fixed training budget can exclude folds with too few training rows.

| Registry ID | Primary modality | Rows × features | What we predict | Held-out unit |
| --- | --- | ---: | --- | --- |
| `Clinical-PDAC-OS1y` | Gene expression | 528 × 17,747 | Death within 365 days of pancreatic cancer diagnosis, classified retrospectively from tumour RNA (172) | Study |
| `Clinical-CRC` | Metagenomics | 957 × 898 | Colorectal cancer versus control, using the stool microbiome (483) | Country and study |
| `Clinical-eICU` | Other | 1,631 × 587 | In-hospital death, predicted six hours after ICU admission (137) | Block of hospitals |
| `Clinical-NAFLD-Fibrosis` | Gene expression | 550 × 15,828 | Liver fibrosis stage on histology (F0 to F4) in patients with fatty liver disease | Study |
| `Clinical-Breast-pCR` | Gene expression | 971 × 12,502 | Pathological complete response at surgery after neoadjuvant therapy for breast cancer, using pretreatment tumour RNA (222) | GEO series |
| `Clinical-Breast-DM5y` | Gene expression | 895 × 10,504 | Distant metastasis within five years in untreated node-negative breast cancer, using tumour expression (224) | Study collection |
| `Clinical-Preterm-Birth` | Other | 231 × 1,161 | Delivery before 37 completed weeks, using maternal plasma proteins (113) | Recruitment site |
| `Clinical-Kidney-Rejection` | Gene expression | 290 × 58,824 | Acute rejection on a kidney transplant biopsy, using blood RNA collected at the same visit (120) | Plate or pair of plates |
| `Clinical-GAinS-SRS1` | Other | 477 × 2,760 | SRS1 versus other sepsis endotypes, using day-one plasma proteins (271) | Block of assay plates |
| `Clinical-ICC-OS18m` | Other | 270 × 7,211 | Overall survival in months, capped at 18, from resected intrahepatic cholangiocarcinoma tumour proteomes | FU-ICC plex block or centre |
| `AML-Cytarabine` | Gene expression | 380 × 19,721 | Ex vivo cytarabine sensitivity of patient specimens, measured as bounded log10 IC50 in µM | Beat AML sequencing wave or FIMM library protocol |
| `Clinical-GBM-OS24m` | Gene expression | 502 × 18,767 | Overall survival in months, capped at 24, from primary glioblastoma tumour RNA | TCGA tissue source group, CPTAC or CGGA sequencing cohort |

The first seven tasks measure transfer between studies, sites or hospitals.
Kidney rejection tests transfer across plate blocks. GAinS tests technical variation
across assay plates. ICC mixes two centre holdouts with three technical
holdouts within one centre. These designs do not establish clinical utility or
prospective performance in an independent health system.

## Cohort decisions and limitations

**Pancreatic cancer.** The five sources are [GDC](https://portal.gdc.cancer.gov/)
TCGA-PAAD (130) and CPTAC-3 (128), [ICGC release 28](https://object.genomeinformatics.org/icgc25k-open/)
PACA-AU (64) and PACA-CA (155), and [GSE79668](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79668)
(51). Each patient contributes one expression profile. For the Nicolle and
Cao patient lists, the loader requires a diagnosis time origin and checks all
samples contributing to a GDC file. CPTAC can pool several primary specimens.
For deceased patients, the recorded death date takes precedence even when
GDC lists a later contact. [Kirby et al.](https://doi.org/10.1016/j.molonc.2016.05.004)
measure survival from diagnosis and use tissue obtained at resection.

The outcome clock starts at diagnosis. The tumour profile can become available
later. Of 219 ICGC cases, 19 have tissue collected on the diagnosis date,
63 on days 1–90 and 137 have no recorded interval. For TCGA, the recorded
[collection date](https://pdc-docs.cancer.gov/pdc-docs/data-dictionary/Sample)
can differ from the date of the procedure that produced the tissue.
Patients must survive until tissue sampling to enter these cohorts. The task
therefore measures a retrospective association in patients with tumour RNA
available. It cannot establish performance at diagnosis or estimate mortality
over the year following specimen collection.
For PDAC, require known vital status and positive follow-up. Count deaths
through day 365 as events. Exclude censoring at or before day 365.

Both ICGC cohorts exclude identified acinar and ampullary disease, known
collection outside days 0–90 from diagnosis, and documented prior treatment
other than surgery. The 90-day window is a benchmark choice to limit delayed
sampling. Missing interval, treatment or confirmation fields remain eligible.
A negative confirmation flag requires a specific carcinoma or invasive
histology. This excludes the two previously selected Canadian donors without
supporting histology. Many Australian specimens carry that flag alongside a
specific carcinoma diagnosis. They remain eligible under the same rule.
These are broad pancreatic cancer cohorts. Canadian laser microdissection
and flow sorting can change tissue composition.

Identical repeated Canadian read counts collapse within sample, analysis,
accession and gene. Conflicting counts affected 90 Ensembl IDs across the
Canadian release. All studies exclude those IDs, including 58 otherwise shared
coding genes. New conflicts fail the build. Both RNA tasks use approved HGNC
symbols and reject blank and ambiguous source identifiers. Intersect the
mapped gene panels before computing per-sample log1p counts per million.

**Colorectal cancer.** [curatedMetagenomicData](https://bioconductor.org/packages/curatedMetagenomicData/)
provides the Japanese Yachida (504), Chinese Yu (128), French Zeller (114),
Austrian Feng (107) and US Vogtmann (104) cohorts. Use one earliest available
adult stool sample per subject, exclude few-polyps controls and transform
species percentage abundances with log1p. Study and country coincide. Collection
timing around colonoscopy and bowel preparation varies, limiting screening claims.
The Japanese cohort includes 73 stage 0 cancers among 258 cases. Feng includes
seven in situ cases. Control populations also differ. In Feng, 45 of 61 controls
have diabetes, fatty liver or hypertension. In Yu, 16 of 54 have diabetes.

Holding out Japan leaves 453 training rows. At a strict budget of 500 rows
the benchmark skips that fold, so the score covers four countries and 453 of
957 test observations. The full-training setting includes all five countries.

**eICU.** Use the [PhysioNet demo 2.0.1 by Johnson and colleagues](https://physionet.org/content/eicu-crd-demo/2.0.1/).
Choose one adult first-unit visit per patient, breaking same-year ties by
identifier because precise chronology is unavailable. Require the stay to extend
past six hours. Reject inverted admission or discharge times and check every
unit stay in that hospitalization for death contradictions. Labs must have both
collection and revision between −24 and +6 hours, in order. Blood pressures use
the same window. Diagnosis and history entries must be available by hour six.
Use full paths for recorded diagnoses and history so repeated leaf names
stay distinct. Remove administrative history statuses. A zero for a code
means it was not recorded in the window. Separate flags mark the presence
of eligible history (1,361 stays) and diagnosis (1,462 stays) entries.
An explicit "No Health Problems" entry counts as recorded history.
The release contains 186 distinct hospital IDs in the eligible stays. Each
matches an entry in the hospital table. The PhysioNet description reports
20 hospitals, so we group by the released IDs without assuming that they
represent 186 independently verified hospitals. Each ID belongs to one of
five blocks assigned by size alone. Of the
587 input columns, 452–463 survive filtering on the full training folds.
Missingness and recorded care intensity can reflect local practice.

**Liver fibrosis.** Combine [GSE135251](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135251)
(206), [GSE162694](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162694) (112),
[GSE174478](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174478) (94),
[GSE130970](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE130970) (71)
and [GSE240729](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE240729) (67).
The final cohort has 107, 151, 137, 110 and 45 samples in stages F0
through F4. The benchmark scores these ordered stages as multiclass labels.
VCU reports six controls without identifying them individually. Exclude all
seven records with both steatosis grade 0 and fibrosis stage 0. This can
remove one genuine case and narrow the F0 population.
Explants and biopsy procedures can confound F4.

**Breast cancer response.** Use pretreatment tumour expression to predict
each study's pathological complete response (pCR) call at surgery after
neoadjuvant chemotherapy. Each fold holds out one GEO series. The table
counts rows after exclusions and consolidation of repeat profiles.

| Series | pCR | Residual disease | Total |
| --- | ---: | ---: | ---: |
| [GSE16446](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE16446) (TOP) | 16 | 98 | 114 |
| [GSE25066](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE25066) (pooled series excluding I-SPY) | 85 | 324 | 409 |
| [GSE32646](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE32646) (Osaka) | 27 | 88 | 115 |
| [GSE41998](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41998) (ixabepilone or paclitaxel) | 67 | 178 | 245 |
| [GSE66305](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66305) (CHER-LOB) | 27 | 61 | 88 |
| **Total** | **222** | **749** | **971** |

- **Study selection.** CHER-LOB replaces the two-channel I-SPY series. All
  five series now use single-channel Affymetrix arrays. The pooled GSE25066
  series still excludes all 83 I-SPY records. Each fold tests transfer to a
  different series, which can include multiple centres.
- **CHER-LOB.** Of 121 participants in the [HER2-positive trial](https://pubmed.ncbi.nlm.nih.gov/26245675/),
  88 had pretreatment samples that passed RNA quality control. The three
  arms combined chemotherapy with trastuzumab, lapatinib or both. The
  [trial definition](https://arts.units.it/retrieve/e2913fde-4d52-f688-e053-3705fe0a67e0/guarneri%20v.pdf#page=3)
  requires no residual invasive cancer in the breast or axillary nodes.
- **Repeated profiles.** Four GSE41998 specimen codes have three labelled
  profiles each. Their clinical fields agree. Treat the code before the
  suffix as a specimen identifier, require a consistent response and use
  the per-gene median. This reduces 253 labelled profiles to 245 rows.
- **Pathology.** Use each study's explicit pCR calls because individual
  pathology reports are unavailable for uniform restaging. In GSE41998,
  the broader `pcrrcb1` endpoint would add 17 positives. Exclude blank and
  unreported calls, including `0` in GSE41998. TOP and CHER-LOB both code
  a negative result as `0`.
- **Features.** Keep probes mapping to one Entrez Gene ID, take the median
  across probes per gene and intersect the five panels. Rank the observed
  genes within each specimen as percentiles with average ranks for ties.
  All 12,502 shared genes have a value in every sample. Upstream normalization,
  tumour subtypes and treatments vary across cohorts. The largest cross-study
  rank correlation between profiles is 0.9443. Only gene expression enters
  the model. The task cannot establish which treatment a patient should receive.

**Breast cancer distant metastasis.** Use the five
[MetaGxBreast](https://bioconductor.org/packages/MetaGxBreast) 1.34.0
ExpressionSets from ExperimentHub. Include node-negative patients recorded as
untreated with a known distant metastasis status and follow-up time. This
historical treatment field does not establish that everyone had surgery alone.
Keep Oxford and Karolinska in UNT only. Dropping both institutions from
TRANSBIG removes all 41 known shared records before splitting.

| Collection | ExperimentHub | Five years in the deposited time scale | Rows | Events |
| --- | --- | ---: | ---: | ---: |
| VDX | EH1114 | 1,825 days | 334 | 105 |
| TRANSBIG | EH1109 | 1,826 days | 117 | 23 |
| MAINZ | EH1095 | 1,800 days | 182 | 28 |
| NKI | EH1104 | 1,826 days | 155 | 47 |
| UNT | EH1112 | 1,825 days | 107 | 21 |

The conversions differ because some studies recorded follow-up in months
or years. For example, [MAINZ](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE11121)
uses 30 days per month in the curated data. An event on the horizon is
positive. Event-free observation through the horizon and later events are
negative. Exclude 54 patients censored earlier. The loader takes the median
across probes per Entrez ID within each sample, intersects the five annotation
panels and ranks observed expression values within each tumour. Missing
values remain missing. Each fold holds out a collection, so platform and
clinical differences can coincide.

**Preterm birth.** [Espinosa et al.](https://doi.org/10.1126/sciadv.ade7692)
provide a [matched case-control panel](https://doi.org/10.5061/dryad.gqnk98srt).
Join by `ORIG_ID`. Add gestational age at sampling to the interval to delivery,
recover whole days and count deliveries before day 259 as preterm. Neither
time variable enters the predictors. Average the 1,196 Olink measurements
by protein name within each sample. The source authors describe upstream
imputation. Hold out Sylhet (48), Karachi (48), Pemba (46), Matlab (48)
or Lusaka (41). The 113 cases among 231 women reflect the sampling design.
The pilot showed weak transfer between sites. These scores cannot estimate
screening performance in the general population.

**Kidney transplant rejection.** [GSE175718](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175718)
links blood RNA to biopsy histology. A positive biopsy shows antibody-mediated
rejection histology or T cell-mediated rejection, including borderline changes.
Restrict controls to polyoma-negative biopsies. Cases have no such restriction,
so polyoma status can contribute to apparent prediction. Among the 311 eligible
samples, keep one per inferred recipient (290 samples, 120 cases). This includes
GC080710_H03 and GC080711_B05, two controls whose deposited gene counts exceed
the archived single-end read totals in SRR14675578 and SRR14675592. The
discrepancy remains unresolved. Match columns by sample title, discard all four
rows named `1-Mar` or `2-Mar` and use log1p counts per million.

[Van Loon et al.](https://europepmc.org/articles/PMC9231008) report 384 samples
from 365 recipients. An audit of autosomal genotype concordance inferred 354
recipients across the deposit. We use its 27 repeat groups (57 samples,
including medium-confidence matches) to prevent leakage. The grouping is
inferred and the difference from the published count remains unexplained.
Within each eligible group, prefer a sample without concurrent Y-gene and
XIST expression when available, then the most detected genes, then the most
counts. The loader records the preferred accessions and retains the sole
eligible sample when the preferred one is outside the task.

Hold out the eight GC0807 plates in five blocks. Plates 10 and 13 contribute
71 samples (30 cases), plate 11 contributes 39 (14), plates 12 and 15
contribute 71 (28), plates 14 and 16 contribute 69 (25), and plate 17
contributes 40 (23). These technical holdouts do not test transfer to new
transplant centres. Recipient identifiers, plate labels and clinical metadata
never enter the RNA features.

**GAinS.** Use day-one plasma from [Mi and colleagues, PXD039875](https://www.ebi.ac.uk/pride/archive/projects/PXD039875).
Remove 22 contamination-associated proteins before log2 transformation and
within-sample median centering. Zero intensity denotes non-detection. Plate
blocks cover 1–6, 7–12, 13–17, 18–23 and 24–28. Upstream IonQuant
match-between-runs crosses these boundaries. The target is a transcriptomic
endotype. Both detection patterns and intensities carry predictive information.
Of 2,760 raw columns, 183 meet the 50% missingness threshold across the pooled
cohort. This count is descriptive. Filtering separately within the five
full training folds retains 181–187 columns before the feature cap.

### Intrahepatic cholangiocarcinoma

The [ICC loader](../src/tabbench_bio/bio/loaders/clinical/icc.py) joins the
7,211 protein IDs shared by [Dong et al.](https://doi.org/10.1016/j.ccell.2021.12.006)
and [Werner et al.](https://www.nature.com/articles/s41467-026-70817-1).
Use only tumour samples. Exclude FU-ICC stage IV and retain UKF R0 cases
without recorded M1. Four timed UKF patients have unknown M status. Margin
and stage information varies by centre, as do postoperative treatments.

Use the reported overall survival intervals. The exact time origin cannot
be verified uniformly from the workbooks. Convert FU-ICC and MSKCC days by
multiplying by 12/365 and use UKF months directly. MSKCC deaths include
both DOD and DOC. A death before 18 months contributes its observed time.
Anyone followed for at least 18 months contributes 18, including someone
censored exactly at the cap. This excludes 48 of the 318 timed patients.

| Held-out group | Timed | Retained | Deaths before 18 months | Censored early |
| --- | ---: | ---: | ---: | ---: |
| FU-ICC plexes 1–7 | 66 | 57 | 20 | 9 |
| FU-ICC plexes 8–14 | 59 | 49 | 14 | 10 |
| FU-ICC plexes 15–22 | 72 | 55 | 14 | 17 |
| MSKCC | 80 | 69 | 17 | 11 |
| UKF | 41 | 40 | 10 | 1 |

Two adjacent FU-ICC plexes both carry the label `Group 06`. Count physical
blocks in workbook order. Both fall in the first block of seven. MSKCC
and UKF use different label-free assays, while FU-ICC uses TMT. The
published matrices already include source processing. About 72% of
targets (195/270) equal 18. RMSE therefore measures prediction of a capped
time among patients with known outcomes and is sensitive to early censoring.
We include only this endpoint for ICC.

### Ex vivo cytarabine sensitivity

The [AML loader](../src/tabbench_bio/bio/loaders/clinical/aml.py) uses 273
[Beat AML 2.0](https://biodev.github.io/BeatAML2/) patients and 107
[FIMM](https://zenodo.org/records/7370747) patients. `AML-Cytarabine` is a
gene expression regression task. It measures cell viability under drug
exposure. Patient response to treatment is outside its scope.

- **Beat AML.** Match RNA accession and subject across the curve, clinical
  and mapping tables. Check the raw wells against these IDs and the DNA
  accession where available. Require manuscript inclusion and AML at
  specimen collection. Pool RNA ID prefixes 15, 16 and 20 (140 specimens),
  then hold out 30 (60) and 40 (73) separately. These are inferred waves.
- **FIMM.** Require agreement across Files 0, 3.1, 3.2, 4, 8 and 9.
  Exclude disputed assay IDs `AML_084_01` and `AML_049_01` and RNA availability
  conflicts `AML_015_02` and `AML_129_01`. From 128 eligible specimens keep
  the lowest eligible suffix per patient. This tie-break implies no collection
  chronology. Hold out ScriptSeq (87) and Nextera (20) separately. All 20
  Nextera assays use MCM medium, while 61 of 87 ScriptSeq assays use CM.
  Library protocol, culture medium and case mix can all affect performance.
- **Target.** Clip well viability to 0–100% before averaging technical
  replicates by dose. Fit the same fractional binomial probit curve to the
  seven Beat AML doses and five FIMM doses on a log10 micromolar scale.
  Verify all 329 RNA-linked Beat AML fits against the published estimates
  within 0.001 log units. Bound the fitted log10 IC50 to the common dose
  interval of 0.0137–10 µM. Of 380 retained estimates, 62 lie at a bound
  and 51 curves do not bracket 50% viability. These are distinct checks.
- **Inputs.** Rank the 19,721 shared genes annotated as protein coding by
  Beat AML within each specimen. Use percentile ranks with average ties.
  No curve, specimen metadata or identifiers enter the predictors.

### Glioblastoma

The [GBM loader](../src/tabbench_bio/bio/loaders/clinical/gbm.py) uses one
primary tumour RNA profile per adult with a historical diagnosis of
glioblastoma. The five folds hold out the following groups in order.

| Held-out group | Patients | At the 24-month cap |
| --- | ---: | ---: |
| [CPTAC-3](https://portal.gdc.cancer.gov/projects/CPTAC-3) | 135 | 40 |
| [CGGA mRNAseq_693](https://www.cgga.org.cn/download.jsp) | 123 | 39 |
| [TCGA-GBM](https://portal.gdc.cancer.gov/projects/TCGA-GBM) other sites | 84 | 18 |
| TCGA-GBM Henry Ford (tissue source 06) | 83 | 20 |
| [CGGA mRNAseq_325](https://www.cgga.org.cn/download.jsp) | 77 | 21 |

Both TCGA groups use sequencing centre 41. Their split tests transfer across
tissue sources. The two CGGA groups come from the same research network.
Case mix, library preparation and gene annotation differ across cohorts.

- **Endpoint.** Use the recorded survival interval in days, capped at 730
  and multiplied by 24/730. Keep deaths with a positive time and survivors
  followed for at least 730 days. Exclude conflicting GDC records with a
  follow-up later than death. GDC measures time from diagnosis. CGGA does
  not specify whether day zero is surgery or diagnosis. The target reaches
  the cap in 138 of 502 patients.
- **GDC.** Require a primary tumour and exclude known procurement dates
  more than 30 days either side of diagnosis. TCGA lacks these dates.
  Require no prior treatment on the TCGA primary diagnosis and check approved
  annotations for reclassification, secondary disease, disqualifying treatment
  and sample quality. Exclude RNA flagged as adjacent normal tissue even
  when its sample barcode indicates primary tumour. Exclude CPTAC cases
  that failed the published
  [pathology review](https://www.cbioportal.org/study/summary?id=gbm_cptac_2021).
  Of 135 retained CPTAC cases, 77 passed that review and 58 lack a review
  result in this release. Prior treatment data cover only part of the cohort.
  For two patients, GDC records death 31 days earlier than cBioPortal.
  We use GDC for all CPTAC survival intervals and cBioPortal for pathology.
- **CGGA.** Require primary grade IV GBM and exclude recorded 1p/19q
  codeletions. This additional filter is specific to CGGA. Its two cohorts
  include 27 IDH-mutant cases, so the historical diagnoses cover a broader
  population than contemporary IDH-wildtype GBM.
- **Features.** Resolve [CGGA](https://www.cgga.org.cn/about.jsp) gene
  symbols using [GENCODE v19](https://www.gencodegenes.org/human/release_19.html).
  Match unversioned Ensembl IDs to [GDC STAR counts](https://docs.gdc.cancer.gov/Data/Bioinformatics_Pipelines/Expression_mRNA_Pipeline/)
  from GENCODE v36. Retain shared protein-coding genes with unambiguous
  symbols, use unstranded counts and apply log1p to counts per million
  within each specimen.

All three regressions support 200 training observations in every outer fold.
The smallest training sets have 201 ICC, 240 AML and 367 GBM rows.

## Dryad access

The preterm loader needs a [Dryad API token](https://datadryad.org/) for
the initial download. Supply it through the `DRYAD_TOKEN` environment variable.
On Windows the loader also reads the `api-token` entry for `TabBench-Bio/Dryad`
from Windows Credential Manager. A verified cache needs no credentials.

Alternatively, place `clinical_targets.csv`, `feature_table.csv` and
`multiomics_feature_key.csv` from Dryad version 321669 in
`clinical_raw/preterm/` under the bio cache root. The loader verifies all
three SHA-256 checksums. On a cluster, prepare the cache once before launching
workers to avoid repeated authenticated requests.

## Reproducing the checks

Install the checkout and pytest with Python 3.13. The ordinary test suite uses
small offline fixtures. For source verification set `TABBENCH_CLINICAL_CACHE`
to a writable **bio** cache directory. An empty directory triggers a multi-GB
build and many individual PDAC and GBM requests. A warm directory reuses the assembled
tables. Keep this cache private.

```bash
uv pip install -e . pytest
TABBENCH_CLINICAL_CACHE="$PWD/.cache/bio" python -m pytest -q tests/bio/test_clinical.py
```

[The registry](../src/tabbench_bio/bio/data/bio_datasets.json) supplies source
URLs, citations, terms and SHA-256 digests. The PDAC and GBM loaders also pin
GDC manifests and verify individual file checksums. PDAC also pins the ICGC
manifests. Both loaders retain verified manifests in the private source
cache for offline reassembly. Fresh builds depend on live services such as
cBioPortal, Dryad and ExperimentHub. A changed source can prevent a cold build.
Keep the verified raw cache for reproducibility. All twelve recipes disable
redistribution of source data.

Rebuild any cached breast pCR task that used I-SPY.
Use `load_bio_dataset(name, cache_dir=root, force_refetch=True)`
from `tabbench_bio.bio.adapter` with the affected registry ID and bio cache
directory. Start a fresh experiment for those tasks. Old frozen partitions
and scores are incompatible. The breast gene intersection changed in every fold.

The audit checks aligned identifiers, row and feature counts, finite targets,
duplicate profiles, forbidden predictors, class coverage and the exact outer test
partition. The cross-study tissue screen flags profile correlations of 0.99
or higher. It cannot rule out a patient re-assayed across studies. Inner
group separation is checked at all seven budgets for seeds 0–4 and 42,
including the adjusted validation fraction for small multiclass samples.
When each class has at least two allocated examples, use the first stratified
training draw that lets one group and its complement each contain all classes.
Preserve the standard class quotas and fail after 100 unsuccessful draws.
In the 3.2.0 audit, seven 20-row draws required a retry, three in eICU and four in fibrosis.
Every model sees the same training rows. Retries leave outer test rows and
label counts fixed.

The benchmark drops columns with more than 50% missing values in the sampled
training data. These tasks also remove training-constant columns before random
feature capping. Missing values then follow each model's configured policy.

The 3.2.0 integration check used Python 3.13, pandas 2.3.3 and NumPy 2.4.6.
At the 2,000-feature cap and 20 training rows, the seven classification tasks
contributed 105 classification scores across DUMMY, LR and LR-TUNED.
The three models agreed on the held-out target digest for every fold.
All 35 tuning runs used grouped validation and completed the seven-candidate
grid. A separate local check of ICC and AML completed all 60 fits
across these three models, five folds and two settings (2,000 features at
20 rows and up to 10,000 features at 200 rows).

At 200 training rows, the mean of the five RMSEs was 4.29 months for DUMMY
and 4.11 for LR-TUNED on ICC. On AML the corresponding errors were 0.646
and 0.652 log10 units. The tuned model beat the training mean in four AML
folds but lost enough on ScriptSeq to erase those gains. These checks use
ordinary TBB regression predictions. The caps apply to the observed targets,
so a model can predict above 18 months or outside the assay range. These
local diagnostics are separate from the published results.

Some Ridge fits at 200 rows raised ill-conditioning warnings. Repeating
all seven tuning candidates in double precision selected the same penalty
in all ten folds. The largest absolute change in a tuned test prediction
was below 0.000006 in the respective target units. Repeating the original
run also reproduced all 30 prediction digests.

The same two settings on GBM produced 30 successful fits. All three models
used identical test targets in each fold at both settings. With 200 training
rows and 10,000 genes, mean fold RMSE was 8.07 months for DUMMY, 8.45 for
LR and 7.84 for LR-TUNED. LR-TUNED beat DUMMY in four folds. On CPTAC its
error was 8.35 months versus 8.23 for DUMMY.

## Replay of the original 46 datasets

Before retiring `MGYS00005380`, we compared cache identities against `54ecf23`
across 230 outer folds, all seven training budgets and all four feature caps.
Every split, training draw and cache path matched. At 2,000 features,
DUMMY and KNN predictions, class probabilities and metrics matched across all 920 fits
using 20 rows and the full training split. The full-training replay of saved
fold scores also produced identical Elo results across all 32 metric and
modality combinations at that cap.

The historical MGYS00001056 and MGYS00005379 caches predate the correction
to multiclass. The replay checked their archived fingerprints and three
observed classes, then corrected only the task type in memory. Both revisions
require refreshed caches for normal use. Against the published predictions,
all 5,086 successful DUMMY results matched across the grid. With the original
CPU count, 459 of 460 KNN results matched exactly. In TDC-AqSolDB fold 2 at
20 rows, two predictions differed at ties for the fifth neighbour and one
changed by less than `1e-12`. Both revisions produced the same local RMSE
(2.348949, compared with 2.348939 in the published run).

## Baseline checks

These are local CPU diagnostics for the source releases above. Each entry is
the unweighted mean of five held-out fold scores at up to 10,000 features and
100 training rows. Use the native DUMMY and RF estimators with default parameters,
fold index as the seed and argmax classification. Higher macro-F1 is better.

| Task | Metric | DUMMY | RF |
| --- | --- | ---: | ---: |
| PDAC | Macro-F1 | 0.4031 | 0.5217 |
| CRC | Macro-F1 | 0.3152 | 0.6480 |
| eICU | Macro-F1 | 0.4780 | 0.4780 |
| Fibrosis | Macro-F1 | 0.0758 | 0.2147 |
| Breast pCR | Macro-F1 | 0.4336 | 0.4454 |
| Breast distant metastasis | Macro-F1 | 0.4334 | 0.4652 |
| Preterm birth | Macro-F1 | 0.3383 | 0.4408 |
| Kidney transplant rejection | Macro-F1 | 0.3594 | 0.5396 |
| GAinS | Macro-F1 | 0.3605 | 0.6614 |

Three results warrant particular care before interpreting a ranking.

- **eICU** had zero positive RF predictions at 100 training rows despite a mean
  AUROC of 0.704. Full training folds gave one positive prediction in total
  and a mean AUROC of 0.801. The fixed decision rule matters sharply here.
- **Breast pCR** had no positive RF predictions in three folds at 100 training
  rows. The mean AUROC was 0.548. With full training folds and a 2,000-gene
  cap, LR identified one of the 27 CHER-LOB responders. RF made one positive
  call, a false positive. Report results by study because treatments,
  tumour subtypes and measurement protocols change together.
- **GAinS** gave a full-training RF AUROC of 0.721 using just binary missingness
  indicators and 0.823 using the measured inputs. For the same diagnostic on
  eICU, missingness alone gave 0.545.
  Run this check after training-only column filtering, replacing features by
  their missing-value masks while retaining the original target.

These checks establish reproducible benchmark inputs and expose limitations.
They do not constitute a full model sweep or clinical validation.
