# ENTITYLENS AI — 5-MINUTE PROJECT DEMONSTRATION GUIDE

**Presenter Script & Step-by-Step Flow for Final Engineering Presentation**

---

## 1. Pre-Demo Setup (Terminal Checklist)

Open a PowerShell terminal in the project directory:

```powershell
cd "d:\EntityLensAI (2)\EntityLensAI\EntityLensAI"
```

Verify tests:
```powershell
python -m pytest -v
```
*(Confirms 69 passing unit tests.)*

Launch the Streamlit web application:
```powershell
python -m streamlit run app.py
```
Open your browser to: [http://localhost:8501](http://localhost:8501).

---

## 2. Minute 0:00 – 1:00: Problem & Solution Overview

- **Navigate to:** The top navigation header.
- **Presenter Script:**
  > *"Good morning, evaluators. In corporate master data management, organizations receive business entity records across multiple vendor and customer databases that lack unified IDs. Traditional SQL joins fail because of spelling errors, acronyms, and missing addresses.*
  >
  > *EntityLens AI is an end-to-end Machine Learning platform that resolves multi-source business records to a reference directory using sub-linear TF-IDF blocking, RapidFuzz string similarity features, a LightGBM gradient-boosted classifier, and an explainable decision layer that guarantees 100% precision on benchmark data."*

---

## 3. Minute 1:00 – 2:30: Live Upload & ML Inference

- **Navigate to:** **Upload & Match** tab.
- **Action:**
  1. Under **Source 1 (Reference)**, upload `dataset/test/test_source1.tsv`.
  2. Under **Source 2 (Target)**, upload `dataset/test/test_source2.tsv`.
  3. Under **Source 3 (Target)**, upload `dataset/test/test_source3.tsv`.
- **Show Evaluators:**
  - The instant file validation cards showing record count, column count, and clean schema validation.
  - Mention: *"Notice the system supports CSV and TSV formats with arbitrary business IDs—it does not rely on hardcoded ID prefixes."*
- **Action:** Click the green **Run Entity Resolution** button.
- **Show Evaluators:**
  - Watch the live 6-stage execution stepper:
    1. Validating input datasets
    2. Generating candidate pairs (TF-IDF character n-gram blocking)
    3. Extracting pairwise similarity features
    4. Running LightGBM inference
    5. Applying matching decisions & reciprocal rules
    6. Preparing resolution results
  - Point to the execution duration: *"Inference over thousands of pairwise combinations executes in under 2 seconds."*

---

## 4. Minute 2:30 – 4:00: Match Explorer & Explainable AI

- **Navigate to:** **Match Explorer** tab.
- **Show Evaluators:**
  - The live search bar with real-time RapidFuzz auto-suggest.
  - Search or select a matched business (e.g. `S1_00001`).
  - **The Accepted Record Card:** Displays both reference record and accepted target records from Source 2 and Source 3.
- **Open Candidate Expander:** *"Candidate Records Considered by Model"*.
  - Show the condition checklist:
    - **Probability Check:** ($P \ge 20.0\%$)
    - **Margin Gap Check:** ($\ge 0.12$)
    - **Name Similarity Check:** ($\ge 65.0\%$)
    - **Reciprocal Check:** (PASS/FAIL)
  - **Filter to "High probability but rejected by rules (Review-worthy)":**
    - Show an example where model probability is high (e.g., 95%) but rejected because of the strict similarity floor.
    - Show the plain-English explanation note:
      > *"⚠️ REVIEW-WORTHY: Model probability is high (95.0%), but the candidate was rejected because: Name similarity was below minimum floor (65.0%)."*
    - Explain: *"This transparency allows enterprise compliance officers to inspect why a match was held back rather than treating AI as a black box."*

---

## 5. Minute 4:00 – 5:00: Model Insights & Benchmark Comparison

- **Navigate to:** **Model Insights** tab.
- **Show Evaluators:**
  1. **Global Feature Importance Chart:**
     - Point out: *"Address token set ratio and address ratio are the highest split-gain features, followed by name token set ratio."*
     - Point out the disclaimer: *"This chart represents global tree split frequency across the training corpus, not individual per-prediction attributions."*
  2. **Offline Error Analysis & Benchmark Findings:**
     - Show the **Decision Rule Ablation** tab: Show how relaxing the strict similarity floor from $65.0 \to 15.0$ in our research benchmark recovers 18% recall while preserving precision.
     - Show the **Perturbation Robustness** tab: Discuss vulnerability to missing addresses, demonstrating genuine scientific error analysis rather than claiming superficial perfection.

---

## 6. Minute 5:00 – 5:30: Downloads & Official Export

- **Navigate back to:** **Upload & Match** (or Overview).
- **Show Evaluators:**
  - The 4 download columns:
    1. `matching_results.tsv`: Official challenge-compatible format.
    2. `candidate_pairs.tsv`: TF-IDF blocking pairs.
    3. `match_explanations.tsv`: Official summary explanation format.
    4. `decision_breakdown.tsv`: Detailed decision transparency export.
  - Click **Download decision_breakdown.tsv** to show the rich export with explicit pass/fail checks and rejection reasons.

---

## 7. Minute 5:30 – 6:00: Anticipated Q&A Answers

**Q1: Why does the deployed model have lower recall (80.3%) than raw LightGBM (99.5%)?**
> *"The deployed Hybrid model enforces a conservative heuristic similarity floor (65.0%) and reciprocal verification. In high-consequence enterprise applications (e.g. anti-money laundering, compliance), false positives carry legal and regulatory penalties, so our production model prioritizes 100% precision."*

**Q2: What is the difference between the deployed model and the optimized experimental model?**
> *"Our error analysis revealed that 96% of false negatives were caused by the strict 65.0 similarity floor rejecting uppercase or corporate legal variants. In our ablation experiments, relaxing this floor to 15.0 recovered recall to 99.38% with 100% precision. However, because perturbation tests showed missing addresses remain a vulnerability, we conservatively retained the original audited model artifact in production until messier real-world datasets are vetted."*

**Q3: Does the system use external APIs or cloud services?**
> *"No. The entire pipeline runs 100% locally on the CPU using sub-linear TF-IDF blocking, RapidFuzz, and LightGBM, ensuring complete data privacy and zero cloud API dependency."*
