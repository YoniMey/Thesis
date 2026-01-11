## 1. System Overview

This dashboard visualizes the performance, data distribution, and deep-dive analysis of Temporal Relation Extraction (TRE) experiments. It supports three main experiment modes:

1. **Closure Run**
2. **Pairs Batches Run** 
3. **Isolated Classifications**

---
## 2. Global Navigation & Layout

The application is divided into two primary sections:
- **Experiments:** Navigation between the three experiment modes (Closure, Pairs, Isolated).
- **Data Overview:** General dataset statistics and analysis.

---

## 3. Experiment View: Single Experiment Main Page

**Applies to:** Closure Run and Pairs Batches Run.
- keep the Exclude/Include Unknown toggle and logics.
### 3.1. Metadata Stats
- Number of Documents
- Total Running Time
- Total LLM Calls
- Total Tokens In / Out Counter
### 3.2. Global Performance Metrics

- **New Feature:** Add a selector to choose the data source for the matrix metrics and per-relation matrices: _All-pairs_/_Direct-predictions_ /_Inferred TLinks_
- _Backend Note:_ Requires aggregation logic update in `Results.py`.
	Display key performance indicators at the top of the page:
	- **Accuracy**
	- **Precision:** Macro / Micro
	- **Recall:** Macro / Micro
	- **F1 Score:** Macro / Micro   
	- **Aggregate Confusion Matrix:**

    
### 3.3. Document Performances: 
- Based on the existing interactive graph.
    
### 3.4. Per-Class Metrics:
- Standard classification metrics per relation type.
    
### 3.5. Confidence Analysis: 
- Raw/Calibrated Confidence vs. Outcomes (retain current implementation).
    
### 3.6. Documents Analysis:
- Retain current implementation.

### 3.7. Deep dive pages:
- Adding **Relation Matrix**
	- **Dimensions:** $N_{entities} \times N_{entities}$.
	- **Cell Logic:** Each cell displays a status combining two factors:
	    1. **Existence:** Is the relation Unknown or Not?
	    2. **Accuracy:** Was it predicted Correctly or Not?
- **Interaction:** Clicking an entity in the text/entity list/matrix must reflect in the entity list/matrix/text (Real-time clicking sync).

#### - **Comparison Page:** Remains the same for those experiments.
---

## 4. Experiment View: Isolated Classifications

**Applies to:** Isolated Classifications mode.
### 4.1. Main Page
- Display standard metrics (Global Performance) and Metadata as defined in Section 3.1 and 3.2.  

### 4.2. Deep Dive Integration: 
- Access to per-document metrics and data.
- **Matrix Visualization:** Add a matrix ($N_{entities} \times N_{entities}$) indicating "Unknown" vs. "Not Unknown" relations.
- Display document text with a list of entities.
- All three components must be interconnected. Clicking an item in one view highlights it in the others:
	1. **Pairs List**
	2. **Document Text**
	3. **Relation Matrix**	
	_Example:_ Clicking a cell in the matrix highlights the corresponding pair in the list and the specific entity spans in the text.

---

## 5. Data Overview Section
A dedicated section for dataset statistics, separate from specific experiments.
- Able to have several datasets
### 5.1. General Statistics
- Total Documents 
- Total Events
- Total Timexs
- Total TLinks
### 5.2. TLinks Analysis
- **Distribution:** Graph and  showing count and percentage of TLink types (Relations Types).
- **Per-Document List:**
    - List of all documents with basic statistics.
    - Option to click into a "Deep Dive" for that specific document.
#### 5.2.1 Deep Dive page:
- Option to navigate through the document list 
- A specific view for inspecting individual documents.
- Text & Entity Visualization
	- **Text View:** Display the full document text.
	- **Entity List:** A sidebar list of entities, separated by **Events** and **Timexs**.
- **Controls:**
    - Option to "Mark All" entities/events/timexs.
    - Option to manually choose specific entities to highlight in the text.
- **Metadata & Stats:**
	- **Timex Metadata:** Display Type and Value for Timex entities.
	- **Document Statistics:** Show all relevant stats for the specific document.
- **Matrix View**
	- Display a matrix showing relation status for each pair (specifically if the relation is Unknown or not).
### 5.3. Difficulty Regression Model
- Add a specific page integrating the `tournament_dashboard.html` data.
- Display difficulty metrics/scores derived from the regression model.
  
  

## Create a new Sync script that load all the relevant data to the dashboard folder (data sets and experiments)
## Use the existing Dashboard folder/data as reference.