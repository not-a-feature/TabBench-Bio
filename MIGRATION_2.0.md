# Clinical endpoint migration

| New dataset ID | Target and cohort | Eligible grid cells | Recorded outcomes |
| --- | --- | ---: | ---: |
| `TCGA-BRCA-Histology` | GDC `primary_diagnosis` on 950 primary-tumor RNA profiles from 941 patients. 764 ductal and 186 lobular. | 24 of 28 | 5,470 |
| `TCGA-HNSC-Grade` | Historical GDC `tumor_grade` on 491 primary-tumor RNA profiles from 491 patients. 62 G1, 304 G2, and 125 G3. | 20 of 28 | 5,470 |
| `MGYS00005285-T2D` | Published `Diabetic` status. 367 samples with one InterPro assembly each, including 183 cases and 184 controls. | 20 of 28 | 5,470 |

The benchmark recorded 16,410 outcomes across 28 grid cells and five folds, including completed fits, failures, and design skips. The three prior endpoints are disabled in the registry under their original IDs so their historical cache identities remain valid.

## Cohort definitions

- **BRCA** requires a classified primary diagnosis and no conflicting informative histology across the case diagnoses. This excludes two profiles from one patient whose diagnosis has no primary classification. The manifest orders the included file UUIDs by their positions in the previous release's expression cohort.
- **HNSC** uses the classified primary diagnosis and keeps recorded G1, G2, and G3. This is a historical annotation endpoint. Anatomical subsite and HPV can help explain grade differences, and conventional grading has limited applicability to HPV-associated oropharyngeal SCC. [CAP recommendations](https://documents.cap.org/documents/hpv-head-neck-update-summary-recommendations.pdf)
- **T2D** uses Qin et al. Table S1. The accession crosswalk matches published IDs for Stage I and trial samples. Stage II matches use sex, age, and Table S2 read counts. The two Stage II records with transposed read counts have the same control label. The manifest excludes two accessions without a published label and one absent from MGnify's sample catalogue. For replicated samples it fixes the lexicographically first assembly accession. Each profile is normalized to counts per million InterPro assignments before `log1p`. [Qin et al. supplementary tables](https://static-content.springer.com/esm/art%3A10.1038%2Fnature11450/MediaObjects/41586_2012_BFnature11450_MOESM372_ESM.xls)

## Release files

Each endpoint has one cleaned JSON file named for its dataset ID. The file pins the order, label, and group identity of the included profiles. MGnify retains study stage, and TCGA retains plate and tissue source. The source workbooks and phenotype crosswalks stay outside the release. The loaders fetch the feature matrices from GDC and MGnify.

The registry specifies each endpoint's download URL and SHA-256. Both fields are part of that endpoint's spec fingerprint. Attach the three JSON files to the GitHub `v2.0.0` release before distributing this registry. For local validation, place the files in `<bio-cache>/clinical_endpoints/`.

TCGA uses patient groups. MGnify uses the existing biological grouping and combines identical feature profiles.

## Release checks

Compare BRCA patient-grouped scores with plate- and collection-site-held-out scores. For HNSC, check class coverage in low-sample cells and report sensitivity to HPV status and subsite. For T2D, compare against age and sequencing-depth baselines and test Stage I to Stage II transfer in both directions. Publish results only after those checks and after freezing the evaluated splits.
