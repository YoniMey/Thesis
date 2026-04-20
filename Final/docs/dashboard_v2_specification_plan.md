# Dashboard V2 — Consolidated Specification Plan

## 1) Purpose

Define a new dashboard version that:
- Reuses the current dashboard foundations (experiment pages, deep-dive pages, comparison pages).
- Aligns the story and navigation with `docs/final_experiments_plan.md`.
- Separates the work into four clear sections: **Preparatory Work**, **Config Selection**, **Inference**, **Analysis**.
- Provides one consistent template for run-level pages and one for comparison pages.

---

## 2) Scope and Principles

### In Scope
- New information architecture (IA) and navigation grouping by phase.
- New/updated pages for Experiments 1a–12 as listed below.
- Reuse of existing closure/pairs run page patterns where possible.
- New comparison pages where selection/decision is required.
- Dataset-level and document-level analysis pages tied to relevant experiments.

### Out of Scope
- Redesign of the visual system.
- New model training code.
- Changing experiment methodology outside `final_experiments_plan.md`.

### UX Constraints
- Keep existing component style and chart language.
- Prefer existing page templates (`ExperimentDashboard`, `DocumentDeepDive`, `ComparisonView`, `DataOverview`, `DatasetDeepDive`).
- Add only fields/charts necessary for the experiment story.

---

## 3) Top-Level Navigation (IA)

Create a new **Experiments V2** section with four phase groups:

1. **Preparatory Work**
2. **Config Selection**
3. **Inference**
4. **Analysis**

Each phase contains experiment entries. Each entry contains one or more pages of type:
- **Overview** (explanation + key outputs)
- **Runs** (one page per run/config, using existing run template)
- **Comparison** (cross-run comparison with winner/decision when applicable)

Also keep **Data Overview** as a separate top-level section, but integrate cross-links from Experiments 11 and 12.

---

## 4) Shared Page Templates

### 4.1 Experiment Overview Template
Mandatory blocks:
- Experiment goal and hypothesis.
- Inputs (dataset split, model(s), dependencies).
- Method summary (what varies vs what is fixed).
- Outputs/artifacts produced.
- Link(s) to Runs and Comparison pages.

### 4.2 Run Page Template (Reuse Current Closure/Pairs Structure)
Mandatory blocks:
- Run metadata (model, dataset, split, mode, seed/config, runtime, calls, tokens).
- Global metrics (accuracy, precision/recall/F1 macro+micro).
- Per-class metrics table.
- Confusion matrix.
- Document performance chart and per-document table.
- Confidence analysis (raw/calibrated where available).
- Deep-dive link list per document.

### 4.3 Comparison Page Template
Mandatory blocks:
- Compared runs table (config columns + key metrics).
- Delta chart(s) vs baseline.
- Winner block (only for config-selection experiments).
- Decision note (why winner chosen; tie-break rule if needed).

### 4.4 Deep-Dive Template (Document)
Mandatory blocks:
- Document text + entity list.
- Relation matrix with existing interaction behavior.
- Pair-level details + correctness status.
- Unknown/inferred/direct tags when applicable.

---

## 5) Phase-by-Phase Experiment Specification

## 5.1 Preparatory Work

### Experiment 1a — Pairs Difficulty Scorer Training
Pages:
1. **Overview**
2. **Feature Screening**
3. **Difficulty Score Test Results**

Required content:
- Explanation of pair difficulty objective and training pipeline.
- Full candidate feature list with correlation outputs.
- **Spearman + Bonferroni stage** visualization/table:
  - feature, rho, p-value, Bonferroni threshold, pass/fail.
- **Mutual Information stage** visualization/table:
  - feature, MI score, rank, selected flag.
- Chosen feature subset clearly marked.
- Test results for predicted difficulty scores (regression metrics + ranking agreement chart).

### Experiment 1b — Document Difficulty Scorer Training
Pages:
1. **Overview**
2. **Correlation & Feature Selection**
3. **Difficulty Score Test Results**

Required content:
- Explanation of document-level difficulty target (`-z-score` based logic).
- Full document feature list.
- Correlation analysis (Kendall/Spearman depending on final method) and significance filtering.
- Selected features and trained model summary.
- Test results of document difficulty scoring and error analysis table.

### Experiment 2 — Confidence Calibration Training
Pages:
1. **Overview**
2. **Calibration Results**
3. **Test-Set Correlation Analysis**

Required content:
- Explanation of isotonic calibration setup.
- Reliability/ece-before-after visuals.
- Correlation results on test sets (confidence vs correctness and/or calibration gain vs baseline confidence).

---

## 5.2 Config Selection

### Experiment 3 — Best Conflict Resolution Mode
Pages:
1. **Overview**
2. **Run: ILP**
3. **Run: ILP + Confidence**
4. **Run: Confidence Merge**
5. **Comparison + Winner**

Required content:
- Reuse current closure run template per run page.
- Comparison page must include winner and rationale.

### Experiment 5+6 — Best Batch Ordering Mode + Oracle
Pages:
1. **Oracle Overview + Results**
2. **Run: Random Ordering**
3. **Run: Difficulty Ordering**
4. **Run: Proximity Ordering**
5. **Comparison (All Ordering Modes)**

Required content:
- First page explicitly contrasts oracle/perfect ordering vs random.
- Each batch mode run page uses closure-run template.
- Comparison page includes all three practical batch modes and winner.

### Experiment 7 — Confidence Threshold Effect
Pages:
1. **Overview**
2. **Runs** (one per threshold setting)
3. **Comparison**

Required content:
- Threshold sweep definition.
- Per-threshold run pages with standard metrics.
- Comparison page with trend chart and selected threshold.

---

## 5.3 Inference

### Experiment 4 — Baseline: Pairs Prediction
Pages:
1. **Overview**
2. **Runs: Raw Pairs**
3. **Runs: Post-hoc Conflict Resolution**

Required content:
- Separate raw vs post-hoc cleaned runs.
- Same metrics blocks for direct comparability.

### Experiment 8 — Full Pipeline (Iterative Closure)
Pages:
1. **Overview**
2. **Runs** (full pipeline configs/models/datasets)

Required content:
- Full configured pipeline details.
- Standard run/deep-dive analytics.

### Inference Unified Comparison Page
Pages:
1. **Inference Comparison (Exp 4 + Exp 8)**

Required content:
- Compare all inference families:
  - Baseline raw pairs
  - Baseline + post-hoc resolution
  - Full pipeline iterative closure
- Stratify by dataset where relevant (main test, MATRES, combined multi-source).

---

## 5.4 Analysis

### Experiment 9 — Ablation Study
Pages:
1. **Overview**
2. **Runs** (one per ablation config)
3. **Comparison**

Required content:
- Explain removed component per run.
- Comparison chart by contribution drop from reference full pipeline.

### Experiment 10 — Document Difficulty Evaluation
Pages:
1. **Overview**
2. **Document Difficulty Analysis**

Required content:
- z-score-based document difficulty distribution.
- Correlation of predicted difficulty vs inference performance.
- Per-document table linking to deep-dive pages.

### Experiment 11 — Isolation & UNKNOWN Relations Analysis
Pages:
1. **Overview (Draft/Design-Needed)**
2. **Per-Dataset Analysis**
3. **Per-Document Analysis**

Required content (minimum agreed now):
- UNKNOWN ratio metrics at dataset and document levels.
- Isolation/island indicators from relation matrix.
- Per-document matrix-based analysis views.

Design note:
- This experiment is currently partially defined; keep an explicit “open design questions” block in the page until finalized.

### Experiment 12 — Cross-Dataset Gold Label Comparison
Pages:
1. **Overview**
2. **Dataset Comparison**
3. **Cross-Dataset Label Agreement/Disagreement Analysis**

Required content:
- Reuse current dataset pages as base.
- Add plan §5.10 comparative outputs (agreement, conflict patterns, coverage).
- Provide comparison summary across datasets.

---

## 6) Data Model and Sync Requirements (Dashboard Data Bundle)

Update sync pipeline so dashboard receives a single consolidated data package with:
- `phases` and `experiments` metadata (id, title, category, dependencies, status).
- `pages` definitions per experiment (overview/runs/comparison).
- `runs` normalized schema (metrics, metadata, per-doc stats, confusion/per-class, confidence blocks).
- `comparisons` schema (run list, deltas, winner fields where applicable).
- `analysis` schema (feature correlations, MI rankings, z-score difficulty, unknown/isolation stats).
- `datasets` enriched with cross-dataset comparison artifacts.

Minimum compatibility target:
- Existing `dashboard/src/data` consumers should still be able to render legacy pages.
- New v2 pages read the expanded schema.

---

## 7) Routing and Page Inventory (Implementation-Oriented)

Recommended route pattern (example):
- `/experiments-v2/preparatory/exp-1a/overview`
- `/experiments-v2/preparatory/exp-1a/features`
- `/experiments-v2/config/exp-3/run/ilp`
- `/experiments-v2/config/exp-3/comparison`
- `/experiments-v2/inference/comparison`
- `/experiments-v2/analysis/exp-11/dataset/:datasetId/document/:docId`

Keep existing routes active during migration; add v2 routes in parallel.

---

## 8) Acceptance Criteria

### A. Navigation and Separation
- All experiments are accessible under exactly one of the four phase groups.
- User can move from phase list → experiment overview → runs/comparison without dead ends.

### B. Experiment Coverage
- Experiments 1a, 1b, 2, 3, 5+6, 7, 4, 8, 9, 10, 11, 12 all have required pages listed above.

### C. Comparison Decisions
- Experiments 3, 5+6, and 7 show winner/selected config explicitly.

### D. Reuse and Consistency
- Run pages for closure-based experiments reuse current closure template blocks.
- Deep-dive interaction logic remains consistent with current matrix/text/entity behavior.

### E. Analysis Deliverables
- Document difficulty analysis and cross-dataset comparison are visible and linked from analysis section.

---

## 9) Open Questions to Finalize

1. **Experiment 11 final definition**: exact metrics and whether to merge with dataset comparison pages.
2. **Threshold run granularity in Experiment 7**: exact threshold set and whether all get separate run pages.
3. **Oracle display in 5+6**: show oracle as a separate experiment card or as first page inside batch-ordering experiment.
4. **Cross-dataset §5.10 mapping**: confirm exact visual outputs required from final plan section.

These are the only unresolved spec points; all other experiment/page requirements are defined.
