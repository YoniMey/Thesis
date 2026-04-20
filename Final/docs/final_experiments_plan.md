# Final Experiments Plan — Temporal Relation Extraction Research

## 1. System Overview

This system extracts temporal relations (TLinks) between events and time expressions from TimeML documents using LLMs via the DSPy framework. Two main prediction pipelines exist:

- **Pairs mode** (`run_pairs_classification`): Direct batch pairwise prediction — the LLM classifies each entity pair independently, with no transitive inference.
- **Closure mode** (`run_tlinks_extraction`): Iterative prediction with transitive closure — after each batch of LLM predictions, transitive closure is computed to infer additional relations. Contradictions are resolved before the next batch.

Key configurable components within the closure pipeline:
- **Batch ordering strategy** — controls which pairs are predicted first
- **Conflict resolution method** — how contradictions from closure are resolved
- **Confidence calibration** — post-hoc calibration of LLM confidence scores via isotonic regression
- **Confidence threshold** — minimum calibrated confidence to accept a prediction (below threshold → UNKNOWN)
- **Difficulty scoring** — learned model predicting pair difficulty to guide batch ordering

All final experiments use **start-point mode** (relations: BEFORE, AFTER, SIMULTANEOUS, VAGUE), focusing on event onset times.

---

## 2. Available Datasets

### 2.1 Dataset Files (`data/datasets/`)

| Dataset | File | Docs | Mode | Relations | Source |
|---------|------|------|------|-----------|--------|
| TimebankNT | `timebankNT.pkl` | 35 | Full interval | B/A/I/II/S/U | NT-converted TML |
| **TimebankNT SP** | `timebankNT_start_point.pkl` | **36** | **Start point** | B/A/S/V | NT-converted TML |
| TimeBank-Dense | `timebank_dense.pkl` | 36 | Full interval | B/A/I/II/S/U | tieval + corrected |
| TimeBank-Dense SP | `timebank_dense_start_point.pkl` | 36 | **Start point** | B/A/S/V | tieval + corrected |
| TimeBank-Corrected | `timebank_corrected.pkl` | 183 | Full interval | B/A/I/II/S/U | Corrected TimeBank 1.2 |
| TimeBank-Corrected SP | `timebank_corrected_start_point.pkl` | 183 | **Start point** | B/A/S/V | Corrected TimeBank 1.2 |
| MATRES-TimeBank | `matres_timebank.pkl` | ~182 | **Start point** | B/A/S/V | MATRES annotations |
| MATRES-Platinum | `matres_platinum.pkl` | ~20 | **Start point** | B/A/S/V | MATRES platinum |

### 2.2 Primary Dataset and Split

**All final experiments use start-point mode datasets only** (relations: BEFORE, AFTER, SIMULTANEOUS, VAGUE).

**Primary dataset**: `timebankNT_start_point.pkl` (36 documents, start-point mode).

**Split** (via `split_dataset`, seed=42, small_threshold=1500, max_tlinks=50000):

| Split          | Count             | TLinks  | Role                                                            |
| -------------- | ----------------- | ------- | --------------------------------------------------------------- |
| **Val**        | 10 not-small docs | ~48,454 | Difficulty scoring, calibration training, hyperparameter tuning |
| **Test**       | 23 docs (19 small + 4 big) | ~39,868 | **Main experiment evaluation set**              |
| **Excluded**   | 3 docs            | —       | Too large (>50K TLinks) or problematic                          |

**Additional test sets**:
- **MATRES-Platinum** (`matres_platinum.pkl`, ~20 docs) — independent held-out evaluation
- **Combined Multi-Source** (new dataset, needs construction) — see §2.4

### 2.3 Dataset Allocation Across Experiments

| # | Experiment | Category | Data Used |
|---|------------|----------|-----------|
| Exp 1 | Difficulty scorer training | Preparatory (done) | Val — first 7 docs (70% of val) |
| Exp 2 | Calibration training | Preparatory (done) | Val — 7 train / 3 test |
| Exp 3 | Conflict resolution | Config selection | Val (10 docs) |
| Exp 4 | Baseline pairs | Inference | Test (23 docs) + MATRES-Platinum + Combined Multi-Source |
| Exp 5 | Oracle difficulty | Validation | Test (23 docs) |
| Exp 6 | Batch ordering | Config selection | Val (10 docs) |
| Exp 7 | Confidence threshold | Config selection | Val (10 docs) |
| Exp 8 | Full pipeline | Final inference | Test (23 docs) + MATRES-Platinum + Combined Multi-Source |
| Exp 9 | Ablation study | Analysis | Test (23 docs) |

### 2.4 Combined Multi-Source Dataset (DECIDED — to be constructed)

A new test dataset combining gold labels from all overlapping sources. **Needs to be built.**

- **Documents**: The ~35 mutual documents present across `timebankNT_start_point.pkl`, `timebank_dense_start_point.pkl`, `timebank_corrected_start_point.pkl`, and `matres_timebank.pkl`.
- **Gold labels**: For each entity pair, the gold label set is the **union** of all gold labels from all datasets. A prediction is correct if it matches **any** gold label in this set.
- **Purpose**: Mitigates annotation noise and inter-annotator disagreements by accepting any annotator-sanctioned relation as correct.
- **File**: `data/datasets/combined_multi_source.pkl` (to be created by extending `data/construct_datasets.py`).


---

## 3. Models

### 3.1 Models for Final Experiments

| Model | ID | Notes |
|-------|----|-------|
| **GPT OSS 120B** | `openai/gpt-oss-120b` | Primary model, via OpenRouter (mostly because of high speed) |
| **DeepSeek V3.2** | `deepseek/deepseek-v3.2` | Secondary model, via OpenRouter (cheap and strong) |

Both use temperature=0.3, max_tokens=50000, timeout=200s.

### 3.2 Models Used in Preparatory Steps

| Step | Models |
|------|--------|
| Difficulty ensemble | DeepSeek V3.2, GPT OSS 120B, Qwen3.5 27B |
| Calibration training | DeepSeek V3.2 (batch+closure), GPT OSS 120B (batch+closure) |

---

## 4. Completed Preparatory Work

### 4.1 Experiment 1 — Difficulty Scorer Training (DONE)

**Goal**: Train a model that predicts how difficult each entity pair is to classify, enabling informed batch ordering (easy pairs first).

| Aspect               | Detail                                                                                                                            |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Training data        | Val split, first 7 docs (70% of val)                                                                                              |
| Ensemble             | DeepSeek V3.2 + GPT OSS 120B + Qwen3.5 27B, 2 runs each (6 total)                                                                 |
| Difficulty metric    | `difficulty = 1 - (correct_count / 6)`                                                                                            |
| Feature selection    | 22 features from ~107 candidates (Bonferroni + mutual information)                                                                |
| Structural regressor | GradientBoostingRegressor, 80/20 pair-level split                                                                                 |
| Combined model       | Two-tower: structural (22 features) + SentenceTransformer (`all-MiniLM-L6-v2`), auxiliary losses (λ=0.3), 100 epochs, patience=15 |
| Saved artifacts      | `results/difficulty_scores/structural_regressor.pkl`, `results/difficulty_scores/combined_model.pt`                               |

**Feature selection process** (two-stage filtering):
1. **Spearman correlation**: For each of the ~107 candidate features, compute Spearman rank correlation with the difficulty score. Spearman measures monotonic (not just linear) relationships, and each correlation yields a p-value indicating the probability of observing that correlation by chance.
2. **Bonferroni correction**: Because 107 tests are run simultaneously, the significance threshold is divided by the number of tests (0.05 / 107 ≈ 0.00047) to control the family-wise false-positive rate. Only features with p-value below this corrected threshold are kept (~30 survive).
3. **Mutual information (MI) ranking**: Among the surviving features, MI is computed using a KNN-based estimator (k=5). MI quantifies how much knowing a feature's value reduces uncertainty about the difficulty score, capturing non-linear dependencies. Features are ranked by MI descending; the top 22 are selected.
   
**Decision**: Use the **combined** model (structural + embeddings).

### 4.2 Experiment 2 — Confidence Calibration Training (DONE)

**Goal**: Train isotonic regression calibrators to map raw LLM confidence scores to calibrated probabilities.

| Aspect            | Detail                                                                          |
| ----------------- | ------------------------------------------------------------------------------- |
| Train docs        | First 7 of val split                                                            |
| Test docs         | Last 3 of val split                                                             |
| Combinations      | {DeepSeek V3.2, GPT OSS 120B} × {batch, closure} = 4 calibrators                |
| Settings          | max_batches_per_doc=40 (batch), unlimited (closure), n_bins=10                  |
| Saved calibrators | `calibrations/isotonic_calibrator_{model}_{mode}.pkl`                           |
| Evaluation        | ECE(Expected Calibration Error) before/after calibration + reliability diagrams |

**Note**: All experiments that use calibration will use the **batch** calibrator (`isotonic_calibrator_{model}_batch.pkl`), not the closure calibrator. The closure calibrators are not used in the final experiments.

### 4.3 Experiment 1b — Document Difficulty Scorer Training (TO DO)

**Goal**: Train a model that predicts how difficult each **document** is to process, based on document-level features. This enables document-level difficulty analysis and correlation studies.

| Aspect               | Detail                                                                                                                            |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Training data        | Val split (10 docs) — run baseline pairs prediction to get F1 scores                                                              |
| Difficulty metric    | `difficulty = -Z_score` where `Z = (doc_f1_macro - mean_f1_macro) / std_f1_macro`                                                 |
| Features extracted   | ~20 document-level features (see below)                                                                                           |
| Feature selection    | Kendall's Tau correlation with Bonferroni correction                                                                              |
| Regression model     | OLS regression or GradientBoostingRegressor                                                                                       |
| Saved artifacts      | `results/document_difficulty/document_difficulty_model.pkl`, `results/document_difficulty/feature_correlations.json`              |

**Document-level features** (extracted by `DocumentFeatures` class):

| Category | Features |
|----------|----------|
| Base counts | `token_count`, `sentence_count`, `event_count`, `timex_count`, `tlink_count` |
| Timex composition | `count_type_date`, `count_type_time`, `count_type_duration`, `date_ratio`, `time_ratio`, `duration_ratio` |
| Ambiguity | `count_unknown`, `unknown_ratio`, `count_linear`, `linearity_score`, `count_simultaneous`, `simultaneous_ratio` |
| Density | `tlink_density`, `events_per_timex`, `avg_sentence_len`, `entity_density_sent` |
| Isolation | `isolated_count`, `isolation_ratio` |

**Training workflow**:
1. Run baseline pairs prediction (Exp 4) on val docs to get per-document F1 scores
2. Compute difficulty scores: `difficulty = -Z_score`
3. Extract document features using `DocumentFeatures`
4. Run Kendall's Tau correlation analysis to rank features
5. Train regression model using top significant features
6. Save model and feature rankings

**Output**:
- Trained document difficulty model
- Feature correlation rankings (which features predict difficulty)
- Top predictive features (expected: `unknown_ratio`, `linearity_score`, `tlink_density`)

**Code**: `tre.analysis.document_difficulty`, `tre.difficulty.document_features`

---

## 5. Experiments to Run

### 5.1 Experiment 3 — Best Conflict Resolution Mode [Config Selection]

**Goal**: Determine the best method for resolving contradictions that arise from transitive closure.

When the closure computation produces a contradiction, the system must resolve it. Three approaches:

| Mode                          | Description                                                                                                                                        | Uses Confidence? |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| **ILP**                       | Integer Linear Programming finds the minimal set of relation changes to make the graph globally consistent.                                        | No (default)     |
| **ILP + Confidence**          | Same ILP solver, but the optimization objective is weighted by calibrated confidence scores. Higher-confidence predictions are harder to override. | Yes (calibrated) |
| **Confidence-based decision** | No ILP. When two relations conflict, the one with higher calibrated confidence wins directly (`confidence_merge_relations`).                       | Yes (calibrated) |

**Setup**:
- Pipeline: Closure mode
- Batch mode: `random` (default, isolates conflict resolution effect)
- Model: GPT OSS 120B (primary)
- Data: Val (10 docs) — configuration selection
- Confidence calibrator: loaded from `calibrations/isotonic_calibrator_{model}_batch.pkl`
- Runs: 1 run per configuration
- **Depends on**: Exp 2 (calibrators)

**Metrics**: F1-macro, F1-micro, accuracy, number of contradictions, number of changed relations by solver, running time.

### 5.2 Experiment 4 — Baseline: Pairs Prediction [Inference]

**Goal**: Establish baseline performance using direct pairwise prediction (no closure, no iterative inference).

**Depends on**: Exp 3 (best conflict resolver, for part b)

#### 5.2a — Raw Pairs Prediction

- Pipeline: `run_pairs_classification` with `apply_closure=False`
- Models: GPT OSS 120B + DeepSeek V3.2
- Data: Test (23 docs) + MATRES-Platinum + Combined Multi-Source
- Evaluate: F1, accuracy, **count contradictions** in the raw predictions (by constructing a closure post-hoc and checking for contradictions without resolving them)

#### 5.2b — Pairs + Post-hoc Conflict Resolution

- Take the raw pairs results from 5.2a
- Apply closure + conflict resolution on the complete set of predictions (`apply_closure=True` in `BatchTLinkPredictor`)
- Conflict resolution: **Best from Exp 3**
- Measure:
  - Number of contradictions detected
  - Number of relations changed by the solver
  - F1 before vs. after resolution

This gives **two evaluation points per model**: raw baseline and cleaned baseline.

### 5.3 Experiment 5 — Oracle Batch Ordering (Heuristic Validation) [Validation]

**Goal**: Validate the core heuristic that ordering batches easy-first leads to better closure results than random ordering. This establishes an **upper bound**: if oracle ordering (with perfect difficulty knowledge) doesn't beat random, no learned difficulty model ever will.

**Depends on**: Exp 4 (baseline predictions used as oracle source)

#### Step 1: Derive Oracle Difficulty Scores from Experiment 4

Take the completed Experiment 4 (Pairs Prediction) results. For each pair `(source, target)` in each document, compute a difficulty score using **calibrated** confidence (calibrator from Exp 2):

```
difficulty = 1.0                       if incorrect
difficulty = 1.0 - calibrated_conf     if correct
```

Correct + high calibrated confidence = easy (low difficulty). Incorrect = always hard (difficulty = 1.0).

This produces a `Dict[doc_name, Dict[(source, target), float]]` — the same format the existing `difficulty_scores` parameter accepts.

#### Step 2: Run Closure with Oracle Ordering vs Random

Run `run_tlinks_extraction` twice on the same test docs:

| Condition | `batch_mode` | `difficulty_scores` |
|-----------|-------------|---------------------|
| Oracle ordering | `difficulty` | Oracle scores from Step 1 |
| Random ordering | `random` | None |

Both use the same fixed settings: best conflict resolution from Exp 3, confidence OFF, same model.

#### Step 3: Compare

- **Oracle >> Random**: The heuristic is validated — ordering matters and the difficulty scorer is worth pursuing.
- **Oracle ≈ Random**: Batch ordering doesn't materially affect closure quality; simplifies the pipeline.

**Setup**:
- Pipeline: Closure mode (`run_tlinks_extraction`)
- Conflict resolution: Best from Exp 3
- Confidence mode: OFF
- Model: GPT OSS 120B (same model used in Exp 4)
- Data: Test (23 docs)
- Calibrator: `calibrations/isotonic_calibrator_{model}_batch.pkl` (for oracle score computation in Step 1)
- Runs: 1 run per condition

**Metrics**: F1-macro, F1-micro, accuracy (with/without UNKNOWN), per-relation F1, number of iterations, number of contradictions.

**Note**: Information leakage (oracle uses the same model on the same data) is intentional — this is an upper-bound experiment, not a generalizable method.

### 5.4 Experiment 6 — Best Batch Ordering Mode [Config Selection]

**Goal**: Determine which batch ordering strategy leads to the best performance in the closure pipeline.

**Depends on**: Exp 3 (best conflict resolver), Exp 5 (hypothesis validation — if Oracle ≈ Random, this experiment may be skipped)

#### Main idea
**Proximity & Difficulty**: Labeling easier pairs first allows the transitive closure to grow more reliably on a foundation of correct predictions. The two strategies differ in how they estimate "easiness":
**Connectivity mode**: Pairs are ordered by how many other entities are already connected to in the temporal graph. Entities that participate in many existing TLinks are prioritized, because labeling their remaining pairs yields the most new transitive inferences per prediction. This purely maximizes closure growth rate.

| Mode           | Strategy                                            | Hypothesis                              |
| -------------- | --------------------------------------------------- | --------------------------------------- |
| `proximity`    | Select pairs with smallest text distance first      | Textual closeness ≈ easier to classify  |
| `difficulty`   | Select pairs with lowest predicted difficulty first | Trained model's difficulty estimate     |
| `connectivity` | Select pairs with highest graph connectivity first  | Well-connected nodes (baseline/control) |

**Setup**:
- Pipeline: Closure mode (`run_tlinks_extraction`)
- Conflict resolution: **Best from Exp 3**
- Confidence mode: OFF
- Model: GPT OSS 120B (primary)
- Data: Val (10 docs) — configuration selection
- Runs: 1 run per configuration
- Difficulty model: Combined (structural + embeddings)

**Metrics**: F1-macro, F1-micro, accuracy (with/without UNKNOWN), per-relation F1, number of iterations, number of contradictions, running time.

### 5.5 Experiment 7 — Confidence Threshold Effect [Config Selection]

**Goal**: Determine the optimal confidence threshold — the minimum calibrated confidence required to accept a prediction. Predictions below the threshold are forced to VAGUE/UNKNOWN.

**Depends on**: Exp 3 (best conflict resolver), Exp 6 (best batch mode)

**Hypothesis**: A well-chosen threshold filters out low-quality predictions, reducing noise entering the closure and improving the reliability of inferred relations.

**Setup**:
- Pipeline: Closure mode
- Batch mode: **Best from Exp 6**
- Conflict resolution: **Best from Exp 3**
- Confidence mode: **ON**, with calibrator loaded
- Models: GPT OSS 120B (primary)
- Data: Val (10 docs) — configuration selection
- Runs: 1 run per threshold

**Threshold values to test**: `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]`

| Threshold | Effect |
|-----------|--------|
| 0.0 | No filtering (all predictions accepted) |
| 0.1–0.3 | Mild filtering, only very uncertain predictions → VAGUE |
| 0.4–0.5 | Aggressive filtering, many predictions → VAGUE |

**Metrics**: F1-macro, F1-micro, accuracy (with/without UNKNOWN), percentage of predictions forced to VAGUE, number of contradictions, iterations.

**Note**: The threshold behavior is implemented in `IterativeTLinkExtractor.forward()` — when `calibrated_confidence < threshold`, the relation is overwritten to UNKNOWN/VAGUE and the confidence is set to `max(1 - calibrated_confidence, threshold)`.

### 5.6 Experiment 8 — Full Pipeline (Iterative Closure) [Final Inference]

**Goal**: Run the complete system with the best configuration determined by Experiments 3, 6, and 7.

**Depends on**: Exp 3 (best conflict resolver), Exp 6 (best batch mode), Exp 7 (best threshold)

**Setup**:
- Pipeline: Closure mode (`run_tlinks_extraction`)
- Batch mode: **Best from Exp 6**
- Conflict resolution: **Best from Exp 3**
- Confidence calibrator: Loaded (if Exp 3 shows benefit from confidence-weighted solving)
- Confidence threshold: **Best from Exp 7**
- Models: GPT OSS 120B (primary) + DeepSeek V3.2 (secondary, for final run)
- Data: Test (23 docs) + MATRES-Platinum + Combined Multi-Source
- Runs: 1 run per model

**Metrics**: F1-macro, F1-micro, accuracy, per-relation F1, iterations, contradictions, running time, iterations-per-100-tlinks, point-biserial correlation (distance vs. correctness).

### 5.7 Experiment 9 — Ablation Study [Analysis]

**Goal**: Isolate the contribution of each component within the closure pipeline by replacing each with a naive/minimal alternative.

**Depends on**: Exp 8 (full pipeline configuration)

**Important**: All ablation variants still use the closure pipeline — we do not remove the closure itself (that would be Experiment 4, the pairs baseline). Instead, each ablation degrades one component to its simplest form.

| Variant | Component Ablated | Replacement | Other Components |
|---------|-------------------|-------------|-----------------|
| **A. Random batching** | Batch ordering | Random pair selection | Best conflict solver, best confidence config |
| **B. Naive conflict resolution** | Conflict solver | Fallback to last known relation (`reset_contradiction(mode="after")`) **NEED TO DECIDE** | Best batch mode, best confidence config |
| **C. Raw confidence** | Confidence calibration | Use raw LLM confidence scores (no isotonic calibration) | Best batch mode, best conflict solver |
| **D. No threshold** | Confidence threshold | Set threshold=0.0 (accept all predictions) | Best batch mode, best conflict solver, calibrated confidence |
| **E. Full pipeline** | — (nothing ablated) | = Experiment 8 | All best components |

**Note on variant B**: The closure will still run, but when contradictions are detected, instead of using ILP to optimally resolve them, the system falls back to the last known non-contradictory relation for each contradicted pair. This is the `reset_contradiction(mode="after")` mechanism already implemented in `TlinkClosure`. **NEED TO DECIDE**

**Setup**:
- Model: GPT OSS 120B (primary)
- Data: Test (23 docs)
- Runs: 1 run per variant

**Analysis**: Component contribution = performance(Full pipeline) − performance(Ablated variant).

### 5.8 Experiment 10 — Document Difficulty Evaluation [Analysis]

**Goal**: Evaluate the document difficulty model (trained in Exp 1b) by comparing predicted difficulty against actual difficulty computed from Exp 4 (Baseline) and Exp 8 (Full Pipeline) results.

**Depends on**: Exp 1b (trained model), Exp 4 (baseline results), Exp 8 (full pipeline results)

**Workflow**:
1. Load trained document difficulty model from Exp 1b
2. For each test document:
   - Compute **actual difficulty** from Exp 4 results: `difficulty_baseline = -Z_score(f1_macro)`
   - Compute **actual difficulty** from Exp 8 results: `difficulty_pipeline = -Z_score(f1_macro)`
   - Compute **predicted difficulty** using Exp 1b model
3. Evaluate correlation between predicted and actual difficulty

**Metrics**:
| Metric | Description |
|--------|-------------|
| Pearson r | Linear correlation between predicted and actual difficulty |
| Spearman r | Rank correlation (robust to outliers) |
| MAE | Mean absolute error of predictions |
| RMSE | Root mean squared error |

**Output**:
- Scatter plot: Predicted vs. Actual difficulty (for both baseline and full pipeline)
- Correlation coefficients and p-values
- Per-document difficulty comparison table
- Analysis: Does the model generalize from val to test?

**Questions to answer**:
- Which features best predict document difficulty?
- Do documents that are hard for baseline remain hard for full pipeline?
- Can we identify "easy" vs "hard" documents before running extraction?

**Code**: `tre.analysis.evaluate_document_difficulty_model()`

### 5.9 Experiment 11 — Isolation & UNKNOWN Relations Analysis [Analysis]

**Goal**: Analyze the patterns of isolated entities and UNKNOWN relations in test documents, and their relationship with document difficulty.

**Depends on**: Exp 4 (baseline results), Exp 8 (full pipeline results)

**Data collected per document**:
| Metric | Description |
|--------|-------------|
| `isolated_count` | Number of entities with ≥ threshold UNKNOWN relations |
| `isolation_ratio` | Proportion of isolated entities |
| `unknown_count` | Total UNKNOWN relations in closure |
| `unknown_ratio` | Proportion of UNKNOWN relations |
| `isolated_entities` | List of isolated entity IDs |

**Analysis**:
1. **Isolation patterns**: Which documents have the most isolated entities?
2. **UNKNOWN distribution**: How are UNKNOWN relations distributed across documents?
3. **Correlation with difficulty**: Do documents with more UNKNOWN relations have lower F1?
4. **Baseline vs. Pipeline**: Does the full pipeline reduce UNKNOWN counts compared to baseline?

**Visualization** (Dashboard):
- **Entities Matrix**: Entity-to-entity matrix showing relation types
  - Purple = Known relation (BEFORE, AFTER, SIMULTANEOUS)
  - Blue = UNKNOWN relation
  - Gray = No data
- "UNKNOWN islands" visible as clusters of blue cells
- Entity legend with isolation status (TP/TN/FP/FN if isolation prediction available)

**Note for Final Report**:
The isolated entities and UNKNOWN relations data provides insights into:
- Temporal structure complexity of documents
- Patterns of annotation uncertainty
- Correlation between isolation rate and extraction difficulty
- Visual identification of disconnected temporal clusters ("islands")

**Code**: Dashboard components in `dashboard/src/components/ui/IsolatedEntitiesMatrix.jsx`

### 5.10 Experiment 12 — Cross-Dataset Gold Label Comparison [Analysis]

**Goal**: Compare gold labels for overlapping documents across all datasets (both full-interval and start-point variants) to quantify annotation disagreements, focusing on UNKNOWN/VAGUE relations.

**Depends on**: None (uses only gold labels from existing datasets)

**Datasets compared**:

| Mode | Datasets |
|------|----------|
| **Start point** | `timebankNT_start_point.pkl`, `timebank_dense_start_point.pkl`, `timebank_corrected_start_point.pkl`, `matres_timebank.pkl` |
| **Full interval** | `timebankNT.pkl`, `timebank_dense.pkl`, `timebank_corrected.pkl` |

**Methodology**:
1. **Identify overlapping documents**: Find the set of documents present in multiple datasets (expected: ~35 docs shared across most datasets)
2. **Align entity pairs**: For each shared document, match entity pairs `(source, target)` across datasets by entity ID
3. **Compare gold labels**: For each aligned pair, record the gold label from each dataset
4. **Compute agreement statistics**: Per-pair and per-document agreement rates

**Analysis dimensions**:

| Dimension | Description |
|-----------|-------------|
| **Label agreement rate** | Percentage of pairs where all datasets agree on the gold label |
| **UNKNOWN/VAGUE disagreement** | Cases where one dataset labels a pair as UNKNOWN/VAGUE but another assigns a definite relation (BEFORE, AFTER, etc.) |
| **UNKNOWN prevalence** | Per-dataset count and ratio of UNKNOWN/VAGUE labels — which dataset is most/least conservative? |
| **Disagreement patterns** | When datasets disagree, what are the most common label pair combinations? (e.g., BEFORE in one vs. UNKNOWN in another) |
| **Per-document disagreement** | Which documents have the highest inter-dataset disagreement? |
| **Start-point vs. full-interval** | Do start-point datasets agree more/less than full-interval datasets? Does the relation-set reduction (6→4 relations) increase or decrease agreement? |

**UNKNOWN-specific analysis**:
- For each dataset pair: count pairs where dataset A says UNKNOWN but dataset B assigns a definite relation
- Identify "UNKNOWN asymmetry": datasets that are systematically more conservative (more UNKNOWNs) than others
- Analyze whether UNKNOWN disagreements cluster in specific documents or are uniformly distributed
- Compare UNKNOWN rates between start-point mode (VAGUE) and full-interval mode (UNKNOWN) — does collapsing INCLUDES/IS_INCLUDED into the relation set affect UNKNOWN rates?

**Output**:
- **Cross-dataset agreement matrix**: Pairwise agreement rates between all dataset combinations
- **UNKNOWN flow table**: For each dataset pair, number of pairs that are UNKNOWN in one but definite in the other (directional)
- **Per-document disagreement heatmap**: Documents × dataset-pairs, colored by disagreement rate
- **Label confusion matrices**: For each dataset pair, confusion matrix of gold labels (showing where they disagree)
- **Summary statistics**: Overall agreement rate, UNKNOWN ratio per dataset, most-disagreed documents

**Questions to answer**:
- How consistent are gold annotations across datasets for the same documents?
- Which dataset has the most UNKNOWN/VAGUE labels, and is that conservatism justified?
- Are there entity pairs that every dataset struggles with (universally UNKNOWN)?
- Does the Combined Multi-Source dataset (§2.4) meaningfully capture these disagreements?
- Are disagreements concentrated in specific relation types or spread evenly?

---

## 6. Execution Plan & Dependencies

### 6.1 Execution Order

```
Phase 0 (Preparatory):
    Exp 1  (Pair Difficulty Scorer)     ← DONE
    Exp 1b (Document Difficulty Scorer) ← Train on val after Exp 4 baseline run
    Exp 2  (Calibration)                ← DONE
                        │
Phase 1:          Exp 3 (Conflict Resolution)     ← uses calibrators from Exp 2
                        │
Phase 2:          Exp 4 (Baseline Pairs)           ← uses best conflict resolver from Exp 3 (for part b)
                        │                          ← Also used to train Exp 1b
                        │
Phase 3:          Exp 5 (Oracle Difficulty)         ← uses predictions from Exp 4
                        │
                  ┌─ If Oracle >> Random: proceed
                  └─ If Oracle ≈ Random: batch ordering doesn't matter, skip Exp 6
                        │
Phase 4:          Exp 6 (Batch Ordering)            ← uses best conflict resolver from Exp 3
                        │
Phase 5:          Exp 7 (Confidence Threshold)      ← uses best from Exp 3 + Exp 6
                        │
Phase 6:          Exp 8 (Full Pipeline)             ← uses best from Exp 3 + 6 + 7
                        │
Phase 7:          Exp 9 (Ablation Study)            ← ablates from Exp 8 config
                        │
─────────── POST-EXPERIMENT ANALYSIS ───────────
                        │
Phase 8:          Exp 10 (Document Difficulty Evaluation)
                        ├─ Uses Exp 1b trained model
                        ├─ Uses Exp 4 results (actual difficulty - baseline)
                        └─ Uses Exp 8 results (actual difficulty - full pipeline)
                        │
Phase 9:          Exp 11 (Isolation & UNKNOWN Analysis)
                        ├─ Analyze test documents from Exp 4 & 8
                        └─ Visualize in dashboard entities matrix
                        │
Phase 10:         Exp 12 (Cross-Dataset Gold Label Comparison)
                        └─ Uses only gold labels from all 7 datasets (no experiment dependencies)
```

### 6.2 Dependency Summary

| Experiment | Depends on | What it needs |
|------------|-----------|---------------|
| Exp 1b (Document Difficulty) | Exp 4 (val run) | Baseline F1 scores for val docs |
| Exp 3 (Conflict Resolution) | Exp 2 | Calibrators |
| Exp 4 (Baseline Pairs) | Exp 3 | Best conflict resolver (for part b) |
| Exp 5 (Oracle Difficulty) | Exp 4 | Baseline predictions (oracle scores) |
| Exp 6 (Batch Ordering) | Exp 3, Exp 5 | Best conflict resolver; hypothesis validation |
| Exp 7 (Confidence Threshold) | Exp 3, Exp 6 | Best conflict resolver + best batch mode |
| Exp 8 (Full Pipeline) | Exp 3, 6, 7 | All best configurations |
| Exp 9 (Ablation) | Exp 8 | Full pipeline configuration |
| Exp 10 (Doc Difficulty Eval) | Exp 1b, 4, 8 | Trained model + baseline/pipeline results |
| Exp 11 (Isolation Analysis) | Exp 4, 8 | Baseline and pipeline results for test docs |
| Exp 12 (Cross-Dataset Gold Labels) | None | Gold labels from all 7 dataset files |

---

## 7. Evaluation Metrics

All experiments report the following metrics (computed by `DocumentResult.compute_all()` and `ExperimentResults.compute_all()`):

### 7.1 Primary Metrics
- **Accuracy**: Overall prediction accuracy
- **F1-macro / F1-micro**: Macro- and micro-averaged F1 across all relation types
- **Precision-macro / Precision-micro**: Macro- and micro-averaged precision
- **Recall-macro / Recall-micro**: Macro- and micro-averaged recall

### 7.2 Variants
- **Included**: All relations including VAGUE/UNKNOWN in evaluation
- **Excluded**: VAGUE/UNKNOWN pairs excluded from evaluation

### 7.3 Per-Relation Metrics
- Precision, recall, F1, support for each relation type (BEFORE, AFTER, SIMULTANEOUS, VAGUE)
- Reported for both "included" and "excluded" variants

### 7.4 Pipeline-Specific Metrics
- Number of iterations (closure mode)
- Number of contradictions detected and resolved
- Number of relations changed by conflict solver
- Running time (total and per-document)
- Total LLM calls
- Iterations per 100 TLinks (efficiency)
- Percentage of predictions forced to VAGUE by threshold (Exp 7)

### 7.5 Analytical Metrics (ExperimentResults level) - maybe do not needed anymore after previous experiments.
- **Point-biserial correlation**: Correlation between entity text distance and prediction correctness (avg distance correct vs. incorrect)
- **Top-K metrics (K=2)**: Confusion matrix and F1/precision/recall where a prediction counts as correct if the gold label is in the top-2 predicted relations
- **TLink count correlation**: Performance (accuracy, F1-macro) binned by number of gold TLinks per document (bins of 10)
- **Word count correlation**: Performance binned by document word count (bins of 100)
- **Document difficulty Z-scores**: Per-document Z-score based on F1-macro deviation from the experiment mean

### 7.6 Subset Breakdown (view_data)
For closure-mode experiments, metrics are computed separately for each TLink subset:
- **all_pairs**: All predicted TLinks (overall)
- **direct_predictions**: Only LLM-predicted pairs (no inferred)
- **inferred_tlinks**: Only transitively inferred pairs
- **corrected_tlinks**: Only pairs modified by conflict resolution

Each subset reports its own confusion matrix, accuracy, F1, precision, recall (both included/excluded variants).

---

## 8. Decisions Summary

### 8.1 Data Decisions (RESOLVED)

| # | Question | Decision |
|---|----------|----------|
| 1 | Which dataset file to use for final runs? | Standard `timebankNT_start_point.pkl` — start-point mode datasets only |
| 2 | Which data split for experiments? | Val (10 docs) for config selection (Exp 3, 6, 7); Test (23 docs = 19 small + 4 big) for final evaluation (Exp 4, 5, 8, 9) |
| 3 | Use big_test (4 docs) for any evaluation? | Yes — merged into the test set (23 docs total) |
| 4 | Run multi-dataset gold label validation? | Yes — new Combined Multi-Source dataset (§2.4) used in Exp 4 and 8 alongside MATRES-Platinum |

### 8.2 Model Decisions (RESOLVED)

| # | Question | Decision |
|---|----------|----------|
| 5 | How many models to run per experiment? | GPT OSS 120B as primary for all experiments. DeepSeek V3.2 as secondary for final run (Exp 8) and baseline (Exp 4) only |
| 6 | Which difficulty model for `difficulty` batch mode? | Combined model (structural + embeddings) |

### 8.3 Experimental Design Decisions (RESOLVED)

| # | Question | Decision |
|---|----------|----------|
| 7 | How many runs per configuration? | 1 run per configuration |
| 8 | Threshold values to test? | `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]` (current values) |
| 9 | Is the ablation study needed? | Yes — keep ablation study (Exp 9) |

### 8.4 Default Settings When Testing Other Components (RESOLVED)

| # | Question | Decision |
|---|----------|----------|
| 10 | Conflict resolution while testing batch modes (Exp 6)? | ILP without confidence (isolates batch effect) |
| 11 | Confidence mode while testing batch modes (Exp 6)? | OFF (isolates batch effect) |
| 12 | Batch mode while testing conflict resolution (Exp 3)? | `random` (default, isolates conflict resolution effect) |

### 8.5 Remaining Open Decisions

| # | Question | Options | Affects |
|---|----------|---------|---------|
| 13 | What is the naive conflict resolution baseline? | Fallback to last known relation (`reset_contradiction(mode="after")`) vs. other naive strategy | Exp 9 variant B (§5.7) |
