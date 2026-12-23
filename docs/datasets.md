# How the 57 benchmark tasks are loaded and split

There are 30 binary, 11 multiclass and 16 regression tasks. **42 use explicit
groups and 15 split by row.** A group can be a person, a single sample, a
study, a technical block or a set of related molecules. The word “grouped”
alone says little about what a score will generalise to.

In the original 52-task database, all runs that saved test targets agreed on
the ground-truth digest for each of the 260 dataset and fold pairs. Within
each task, no test row index occurs in two folds. That check cannot identify
two rows from the same person. We retained results for 46 tasks. The
[eight-task rerun](../configs/grid_tdc_icc_aml.json) covers the six corrected
TDC splits, ICC and AML. Their fold sizes below come from the public source
files and TBB's split code.

## Findings that affect interpretation

1. **Identical inputs still cross folds in both ChEMBL tasks.** In 386 of
   7,671 rows, another fold has the same 2,048-bit input. This can reward
   memorisation, although the labels may differ. The effect on scores is
   unknown. The previous TDC splits had the same problem in 1,621 of
   42,612 rows. With the new groups, none of those 42,612 inputs cross
   folds at either width used by the benchmark.
2. **Three OpenML tasks reuse the same expression collection.** All 546
   colon/kidney and all 324 ovary/lung profiles also occur in uterus/other
   on their shared probes. They ask different questions. Counting them as
   three independent replications would overstate the evidence. Report a
   sensitivity analysis giving GEMLeR one vote. The two Tox21 assays also
   draw from a common collection.
3. **Five folds rarely mean five centres.** Several clinical tasks conflate
   study, protocol and patient mix. Kidney rejection holds out plates
   after selecting one sample per inferred recipient. GAinS uses assay plates.
   Three ICC groups share a centre. AML spans only two
   studies. For breast pCR, CRC, ICC and AML report per-fold scores alongside
   the average. Test set sizes and sources of shift vary substantially.
4. **Large row counts can mask small populations.** The MGnify maps link
   1,450 skin profiles to just 17 people and 674 profiles to 20 people.
   Splitting by person protects the boundary, but a person with many profiles
   can contribute many predictions. Several smaller classification tasks
   have as few as two examples of one class in a test fold.

## Common procedure

- The [registry](../src/tabbench_bio/bio/data/bio_datasets.json) supplies the
  endpoint, source and recipe. The [adapter](../src/tabbench_bio/bio/adapter.py)
  keeps numeric features, drops missing targets and aligns group IDs.
  Source-specific eligibility and precomputed assay processing can precede
  this step. The [full grid](../configs/grid_sweep_all.json) removes classes
  with fewer than ten observations across the task before splitting.
- For a fresh experiment, [TBB](../src/tabbench_bio/benchmark.py) uses shuffled
  stratified five-fold CV for classification, with the grouped variant when
  groups exist. Regression uses shuffled KFold for rows or deterministic
  GroupKFold for groups. The shuffle seed is 0. Fold indices 0–4 select
  complementary partitions. The [frozen manifest](../src/tabbench_bio/split_manifest.py)
  takes precedence on replay. The 52-task manifest contains the old TDC
  partitions and omits ICC, AML, GBM, breast cancer metastasis, preterm birth
  and kidney transplant rejection. Start a fresh experiment to freeze the
  57-task roster. For replay, select the tasks in the original manifest.
- Only training rows are subsampled. Classification preserves class quotas
  and regression takes a seeded random sample. A fixed budget above the
  available training size is skipped. TBB estimates prevalence and
  removes columns with over 50% missing values on the sampled training rows.
  The twelve clinical tasks also drop training constants. The feature cap
  samples columns by fold seed. Each model handles remaining missingness.
  [Inner validation](../src/tabbench_bio/tuning.py) respects explicit groups.
- Tables give the **evaluated** row count and test sizes in fold order.
  B means binary, M multiclass and R regression. The counts describe the
  full training setting. Some fixed training budgets cover fewer folds.

## Cohorts with five prespecified groups

The [cohort loaders](../src/tabbench_bio/bio/loaders/clinical/) align source IDs,
check for exact duplicate profiles, apply a fixed permutation and strip row
identifiers. Each fold holds out one group. For small classification samples,
TBB can repeat a training draw to allow grouped validation with every class
on both sides. The three regressions use the ordinary random training draw.
[Clinical methods](clinical.md) gives exclusions, assay details and sources.
All twelve tasks carry the Clinical tag.

| Dataset | Task | Rows | Test rows in folds 0–4 | Input and target | What stays together and what to watch |
| --- | --- | ---: | --- | --- | --- |
| `Clinical-PDAC-OS1y` | B | 528 | 130 / 155 / 128 / 51 / 64 | Tumour RNA from GDC, ICGC and GEO, shared coding genes and log counts per million. Death by day 365 from diagnosis. | One study out. Sampling can occur after diagnosis, so the task is retrospective. Early censoring removes patients. |
| `Clinical-CRC` | B | 957 | 128 / 107 / 504 / 114 / 104 | Adult stool species abundances from curatedMetagenomicData, earliest sample per person, log1p and 0.1% training prevalence. Colorectal cancer vs control. | One study per country. Case definitions and study protocols vary together. One fold has 504 of 957 rows. |
| `Clinical-eICU` | B | 1,631 | 326 / 326 / 326 / 327 / 326 | eICU demo records through hour six, including labs, vital signs, history and admission codes. In-hospital death. | One stay per person. Balance 186 whole hospitals across five blocks by size. Same-year admissions use an ID tie-break. Documentation varies by hospital. |
| `Clinical-NAFLD-Fibrosis` | M | 550 | 206 / 112 / 71 / 94 / 67 | Five GEO liver RNA studies, shared genes and log counts per million. Histological stage F0–F4. | One study out. Exclude seven possible controls at VCU. Stage is ordinal but the benchmark scores it as a nominal class. |
| `Clinical-Breast-pCR` | B | 971 | 409 / 245 / 114 / 115 / 88 | Pretreatment microarrays from five GEO series. Collapse repeated profiles, median probes per gene, then rank within sample. Pathological complete response at surgery. | One series out. Remove I-SPY from the pooled series. The HER2-positive CHER-LOB trial changes both treatment and case mix. |
| `Clinical-Breast-DM5y` | B | 895 | 182 / 334 / 117 / 107 / 155 | Tumour expression ranks from MetaGxBreast. Distant metastasis within five years. | MAINZ, VDX, TRANSBIG, UNT and NKI. Keep Oxford and Karolinska only in UNT. Exclude early censoring. |
| `Clinical-Preterm-Birth` | B | 231 | 41 / 48 / 48 / 46 / 48 | Maternal plasma proteins from AMANHI and GAPPS. Delivery before 37 weeks. | Lusaka, Matlab, Karachi, Pemba and Sylhet. Matched sampling and weak transfer limit interpretation. |
| `Clinical-Kidney-Rejection` | B | 290 | 69 / 71 / 71 / 39 / 40 | Blood RNA from GSE175718. Rejection on the concurrent transplant biopsy. | Five plate blocks with one eligible sample per inferred recipient. |
| `Clinical-GAinS-SRS1` | B | 477 | 111 / 89 / 106 / 94 / 77 | Day-one plasma proteins from PRIDE. Remove 22 contaminants, treat zeros as missing, log2 and median-centre each sample. SRS1 vs other endotypes. | 28 plates divided into five contiguous blocks in one study. Missingness alone predicts some of the label. Only 181–187 proteins survive full-fold filtering. |
| `Clinical-ICC-OS18m` | R | 270 | 69 / 57 / 55 / 49 / 40 | Shared tumour proteins from FU-ICC, MSKCC and UKF. Overall survival capped at 18 months. | MSKCC, FU 1–7, FU 15–22, FU 8–14, UKF in fold order. Exclude 48 early censors. 195 targets equal the cap. |
| `AML-Cytarabine` | R | 380 | 140 / 87 / 73 / 60 / 20 | Beat AML and FIMM RNA ranks within each sample. Refit bounded log10 cytarabine IC50 in µM from ex vivo measurements. | Beat waves 1+2, ScriptSeq, wave 4, wave 3, Nextera. One specimen per patient. The 20-person Nextera fold also shifts culture medium. |
| `Clinical-GBM-OS24m` | R | 502 | 135 / 123 / 84 / 83 / 77 | Primary glioblastoma RNA, 18,767 shared coding genes. Predict overall survival capped at 24 months using each cohort's recorded interval. | CPTAC, CGGA-693, other TCGA sites, TCGA Henry Ford, CGGA-325. Both TCGA groups share a sequencing centre. [Cohort and timing details](clinical.md#glioblastoma). |

## OpenML and GEO expression arrays

The [OpenML loader](../src/tabbench_bio/bio/loaders/openml.py) uses the dataset
ID and a fixed target column. It takes the supplied feature table and creates
fresh row folds. Original challenge splits and study IDs are not supplied to
the splitter. All ten OpenML tables matched the stored labels by row and
had no exact repeated full input within a task in the source check.
[GEO](../src/tabbench_bio/bio/loaders/geo.py) reads SOFT sample values on
the selected platform and matches the subtype characteristic by accession.

| Dataset | Task | Rows | Test rows in folds 0–4 | Input and target | What stays together and what to watch |
| --- | --- | ---: | --- | --- | --- |
| `OpenML-1138` | B | 1,545 | 309 / 309 / 309 / 309 / 309 | GEMLeR uterus vs other tissues, expression arrays. | Rows. Includes the samples from both GEMLeR pairs below. |
| `OpenML-1137` | B | 546 | 110 / 109 / 109 / 109 / 109 | GEMLeR colon vs kidney. | Rows. All 546 profiles also match 1138 on 9,756 shared probes. |
| `OpenML-1140` | B | 324 | 65 / 65 / 65 / 65 / 64 | GEMLeR ovary vs lung. | Rows. All 324 profiles also match 1138 on 9,813 shared probes. |
| `OpenML-1083` | M | 214 | 43 / 43 / 43 / 43 / 42 | MouseType expression, seven supplied classes. | Rows. Numeric classes have limited biological documentation. One fold has only two examples of a class. |
| `OpenML-1084` | M | 220 | 44 / 44 / 44 / 44 / 44 | Burkitt lymphoma expression, three supplied classes. | Rows. The numeric classes alone do not establish clinical subtypes. |
| `OpenML-1088` | M | 383 | 77 / 77 / 77 / 76 / 76 | VariousCancers expression, nine observed classes. | Rows. Numeric labels and little batch information limit interpretation. |
| `OpenML-1106` | M | 190 | 38 / 38 / 38 / 38 / 38 | Global Cancer Map expression, 14 tumour classes. | Rows. All 14 survive the filter. Some classes have only two cases per test fold. |
| `OpenML-46983` | R | 71 | 15 / 14 / 14 / 14 / 14 | Bacillus subtilis gene expression and log riboflavin production. | Rows. Only 56–57 observations are available for training. |
| `OpenML-1458` | B | 200 | 40 / 40 / 40 / 40 / 40 | ARCENE serum mass spectra, cancer vs normal. | Rows. Public training and validation rows are pooled. The hidden challenge set is excluded. Includes 3,000 synthetic distractors. |
| `OpenML-430` | R | 274 | 55 / 55 / 55 / 55 / 54 | mtp2 molecular descriptors and melting point (oz1143). | Rows. This molecular task has no scaffold holdout. Related compounds may cross folds. |
| `GEO-GSE10893` | M | 165 | 33 / 33 / 33 / 33 / 33 | GPL8864 breast microarrays, intrinsic subtype. | Rows. The labels Claudin-low (9) and Claudin (6) both fall below ten. This leaves 165 of 180 arrays and five classes. No patient grouping. |

## TCGA, blood methylation and metabolomics

[TCGA](../src/tabbench_bio/bio/loaders/tcga.py) matches primary tumour STAR
TPM profiles to a curated label and patient manifest. The
[GEO methylation loader](../src/tabbench_bio/bio/loaders/geo_matrix.py)
takes 30,000 complete beta-value probes with the lowest stable ID hashes.
This avoids selecting on the target, but completeness is evaluated across
the source cohort, including future test samples. The later feature cap is
a separate operation. The [metabolomics loader](../src/tabbench_bio/bio/loaders/metabolomics.py)
uses only the specified study and analysis.

| Dataset | Task | Rows | Test rows in folds 0–4 | Input and target | What stays together and what to watch |
| --- | --- | ---: | --- | --- | --- |
| `TCGA-BRCA-Histology` | B | 950 | 190 / 190 / 190 / 190 / 190 | Primary breast tumour RNA, ductal vs lobular carcinoma. | Patient. 950 profiles represent 941 patients. Neither plate nor tissue source site is held out. |
| `TCGA-HNSC-Grade` | M | 491 | 99 / 98 / 98 / 98 / 98 | Primary head and neck tumour RNA, grade G1–G3. | Patient. One profile per person. Anatomical site and HPV case mix can influence grade. |
| `GEO-GSE40279-Methylation-Age` | R | 656 | 92 / 138 / 107 / 154 / 165 | Whole-blood methylation and chronological age. | Keep each of nine plates intact. Plate and age distributions differ. |
| `GEO-GSE42861-Methylation-RA` | B | 689 | 138 / 138 / 138 / 138 / 137 | Leukocyte methylation and rheumatoid arthritis status. | GEO sample accession. Unique sample IDs give no additional protection against donor or plate overlap. |
| `GEO-GSE50660-Methylation-Smoking` | M | 464 | 93 / 93 / 93 / 93 / 92 | Blood methylation and never, former or current smoking. | GEO sample accession. Only 22 current smokers, as few as four per test fold. |
| `GEO-GSE147221-Methylation-Schizophrenia` | B | 679 | 136 / 133 / 139 / 135 / 136 | Schizophrenia status from processed signal supplement. Omit detection p-values. | Plate inferred from sample titles. Source QC already excluded 41 samples, including seven technical controls. |
| `MW-ST001000-CD-UC` | B | 121 | 25 / 24 / 24 / 24 / 24 | Metabolomics Workbench AN001880, log1p abundances. Crohn’s disease vs ulcerative colitis. | PRISM participant. The 43 external UMCGIBD participants are excluded. No batch holdout. |

## Microbiome profiles

[MGnify](../src/tabbench_bio/bio/loaders/mgnify.py) uses log1p InterPro
counts, with the diabetes exception below. For metadata tasks keep labels
with at least 30 rows, which may represent far fewer people. Start with the
[curated sample groups](../src/tabbench_bio/bio/data/mgnify_groups.json)
and merge groups linked by identical full float32 profiles. Multiple profiles
can correspond to one accession. The [cirrhosis loader](../src/tabbench_bio/bio/loaders/metagenomics.py)
uses a separate binary marker matrix.

| Dataset | Task | Rows | Test rows in folds 0–4 | Input and target | What stays together and what to watch |
| --- | --- | ---: | --- | --- | --- |
| `MGYS00005384` | B | 674 | 143 / 125 / 114 / 145 / 147 | Recorded host sex from skin microbial and viral profiles. | ENA participant ID. All visits, body sites and sequencing types stay together. Only 20 people in the map. |
| `MGYS00005285-T2D` | B | 367 | 74 / 74 / 73 / 73 / 73 | Qin gut microbiome, type 2 diabetes vs control. Match clinical labels and use log1p counts per million assignments. | One assembly per labelled sample, alias groups plus exact matches. Study stage and treatment remain possible confounders. |
| `MGYS00006282` | B | 256 | 52 / 51 / 51 / 51 / 51 | Host sex in a dietary intervention cohort. | Participant code in the ENA alias. All arms and visits for a person stay together. |
| `MGYS00002425` | B | 394 | 79 / 79 / 79 / 78 / 79 | Recorded sex in preterm infant gut samples. | Infant ID. A longitudinal study with several records per infant. |
| `MGYS00005381` | B | 218 | 55 / 39 / 48 / 39 / 37 | Rural village vs periurban shantytown from microbial profiles. | Household within community, or accession for environmental records. Both communities appear in training and test. |
| `MGYS00001255` | B | 152 | 31 / 31 / 30 / 30 / 30 | Host sex from baseline stool profiles in an HIV study. | Sample alias. The matrix contains only baseline records. Six female observations per fold. |
| `MGYS00001056` | M | 306 | 61 / 64 / 62 / 60 / 59 | Oral, gut or vaginal origin in Human Microbiome Project profiles. | Source participant ID. Repeated sites stay together. The smaller overlapping task is disabled. |
| `MGYS00005379` | M | 1,450 | 292 / 256 / 302 / 320 / 280 | Skin study material codes ss, sw and cut. | Curated subject mapping. Only 17 people for 1,450 rows, with 1,289 labelled ss. |
| `gut-cirrhosis` | B | 232 | 47 / 46 / 47 / 46 / 46 | MetAML stool marker presence, cirrhosis vs matched controls from one study. | Subject ID. Keep markers present in at least 10% of sampled training rows. No external cohort. |

## Sequence embeddings and crop genetics

The [local loader](../src/tabbench_bio/bio/loaders/local.py) reads pinned
embedding tables and removes target and group columns. [FusionAI](../src/tabbench_bio/bio/loaders/fusionai.py)
extracts partner vectors from its source archive. The [crop loader](../src/tabbench_bio/bio/loaders/genomic_prediction.py)
matches unique plant-line IDs across the genotype and phenotype CSV files
and retains lines with a numeric target.

| Dataset | Task | Rows | Test rows in folds 0–4 | Input and target | What stays together and what to watch |
| --- | --- | ---: | --- | --- | --- |
| `local-BRCA_Evo2-VEP` | M | 3,893 | 780 / 778 / 778 / 779 / 778 | Evo2 reference and variant embeddings, functional, intermediate or loss of function. | Hash of the exact reference sequence. Neighbouring, overlapping sequence windows can still cross folds. |
| `FusionAI-NTv2-GeneFusion` | B | 51,859 | 10371 / 10372 / 10372 / 10372 / 10372 | Two NTv2 partner embeddings, fusion vs synthetic negative. | Connected components of shared exact partner vectors. Similar sequences can cross folds. Negative construction affects the question. |
| `local-DeepLoc2-Fungi-ESM2` | B | 5,841 | 1186 / 1129 / 1120 / 1208 / 1198 | Fungal ESM-2 proteins, membrane associated vs soluble. | One published homology partition out. Five partitions in the source training and validation material. |
| `local-PEER-BetaLactamase-ESM2` | R | 5,198 | 1039 / 1038 / 1038 / 1046 / 1037 | ESM-2 mutant protein embeddings, TEM-1 activity. | Mutated residue position. Alternative substitutions stay together. All mutants come from one protein. |
| `gp-maize-FT` | R | 391 | 79 / 78 / 78 / 78 / 78 | Maize SNPs and flowering time. | Random plant lines. Relatives can occur on opposite sides. |
| `gp-rice-FT` | R | 327 | 66 / 66 / 65 / 65 / 65 | Rice SNPs and flowering time. | Random plant lines. Population structure can carry across folds. |
| `gp-soy-YLD` | R | 5,014 | 1003 / 1003 / 1003 / 1003 / 1002 | Soybean SNPs and yield. | Random plant lines. No family or environment holdout. |
| `gp-switchgrass-HT` | R | 514 | 103 / 103 / 103 / 103 / 102 | Switchgrass SNPs and height. | Random plant lines. Relatedness is unrestricted. |

## Molecular fingerprints

[TDC](../src/tabbench_bio/bio/loaders/tdc.py) reads Harvard Dataverse tables.
[ChEMBL](../src/tabbench_bio/bio/loaders/chembl.py) requires release 37 and
exact, unflagged pChEMBL measurements. Both standardise parent molecules,
drop conflicting binary labels, take the median for repeated continuous
measurements and compute 2,048-bit Morgan fingerprints of radius two.
The group is a Bemis–Murcko scaffold with chirality. Acyclic molecules fall
back to their individual canonical parent structures. The fingerprints omit
chirality, so even distinct groups can have identical feature vectors.
[Tox21](../src/tabbench_bio/bio/loaders/moleculenet.py) and TDC join scaffold
groups connected by identical full inputs. TDC also joins molecules that
match after any one of the five seeded 2,000-bit selections. This matters
for AqSolDB, where grouping on full inputs alone left six test rows with
matching training inputs at the smaller cap. Connected components keep the
same groups across all cells without consulting targets or dropping rows.

The last column reports full vectors shared by at least two test folds and
the number of affected rows. For each of these rows the same vector occurs
in its training pool before training subsampling. A smaller feature cap can
create additional matches.

| Dataset | Task | Rows | Test rows in folds 0–4 | Input and target | What stays together and what to watch |
| --- | --- | ---: | --- | --- | --- |
| `TDC-BBB-Martins` | B | 1,954 | 391 / 391 / 391 / 391 / 390 | Blood–brain barrier penetration. | 1,178 components. Zero matches across folds at both widths. |
| `TDC-AMES` | B | 7,255 | 1453 / 1453 / 1450 / 1450 / 1449 | Ames mutagenicity. | 2,702 components. Zero matches across folds at both widths. |
| `TDC-CYP3A4-Veith` | B | 12,300 | 2461 / 2460 / 2459 / 2461 / 2459 | CYP3A4 inhibition. | 7,754 components. Zero matches across folds at both widths. |
| `TDC-AqSolDB` | R | 9,562 | 1913 / 1913 / 1912 / 1912 / 1912 | Aqueous solubility. | 4,189 components. Zero matches across folds at both widths. |
| `TDC-Lipophilicity-AstraZeneca` | R | 4,200 | 840 / 840 / 840 / 840 / 840 | Lipophilicity. | 2,415 components. Zero matches across folds at both widths. |
| `TDC-LD50-Zhu` | R | 7,341 | 1538 / 1451 / 1451 / 1451 / 1450 | Acute toxicity, LD50. | 3,520 components. Zero matches across folds at both widths. |
| `CHEMBL206` | R | 4,544 | 909 / 909 / 909 / 909 / 908 | Oestrogen receptor pChEMBL. | Scaffold. 108 shared vectors, 262 rows. |
| `CHEMBL2034` | R | 3,127 | 626 / 626 / 625 / 625 / 625 | Glucocorticoid receptor pChEMBL. | Scaffold. 51 shared vectors, 124 rows. |
| `MoleculeNet-Tox21-SR-MMP` | B | 5,709 | 1163 / 1136 / 1137 / 1137 / 1136 | Mitochondrial membrane potential assay, measured labels only. | Scaffold plus identical inputs. Zero shared vectors. Same source collection as NR-AhR. |
| `MoleculeNet-Tox21-NR-AhR` | B | 6,429 | 1284 / 1286 / 1288 / 1286 / 1285 | Aryl hydrocarbon receptor assay, measured labels only. | Scaffold plus identical inputs. Zero shared vectors. Assay-specific missing labels change the cohort. |

## Verification and replay

These numbers concern the original combined results and the eight source
builds. To check a different release, group non-null ground-truth digests
in the attempts table by dataset and fold. Decode one ground-truth CSV per
pair using [read_result_blob](../src/tabbench_bio/io_utils.py), preserve its
row index and check that all five sets of indices are disjoint. A row count
alone cannot verify biological separation.

For the OpenML check I used the original ARFF files, verified their published
checksums and matched each saved target to its source row. For
[1137](https://www.openml.org/d/1137), [1138](https://www.openml.org/d/1138)
and [1140](https://www.openml.org/d/1140), discard `ID_REF` and `Tissue`,
align probes by name and compare the float32 rows on the intersection for
each pair. The two smaller tasks have zero matches with each other. The
[GSE10893 matrix](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE10893)
explains the two small labels removed by the class filter. Do not combine
them without confirming their annotation.

For the fingerprint check I used the pinned TDC and Tox21 tables and
[ChEMBL release 37](https://www.ebi.ac.uk/chembl/). I matched their targets
by saved test index and checked that every scaffold or
component occurred in just one fold. Group the bytes of each complete
2,048-bit input by equality and count distinct folds per vector. Count all
rows in groups spanning multiple folds. This test precedes the feature
and sample caps. The [ChEMBL API](https://www.ebi.ac.uk/chembl/api/data/docs)
returned all 7,966 and 6,155 pChEMBL-bearing records for the two targets
before filtering. I applied the repository's standard activity filters
and fingerprint code. See the [ChEMBL terms](https://chembl.gitbook.io/chembl-interface-documentation/about)
before reusing the underlying data.

For the other existing tasks, the descriptions follow the loader code,
registry and recorded test rows. A complete source rebuild or donor-level
identity audit across all studies remains outside this check.

## Five disabled entries

These remain in the registry to interpret older results. Default runs exclude
them.

| Registry ID | Former task and split | Active replacement or overlap |
| --- | --- | --- |
| `TCGA-TCGA-BRCA_Gene-Expression-Quantification` | Breast tumour vs normal RNA, grouped by patient | The active breast task predicts histology among primary tumours. |
| `TCGA-TCGA-HNSC_Gene-Expression-Quantification` | Head and neck tumour vs normal RNA, grouped by patient | The active task predicts grade among primary tumours. |
| `MGYS00005285` | Host sex from gut profiles, grouped by sample and identical profile in the current loader | The active task uses curated diabetes labels and one assembly per sample. |
| `MGYS00005380` | Body site, grouped by HMP participant | All 250 unique samples and 63 participants occur in `MGYS00001056`. |
| `Clinical-RCC-OS24m` | CheckMate 025 renal cancer mortality at 24 months, grouped by inferred trial centre | No direct replacement. |
