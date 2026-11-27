# ENTITYLENS AI

**A Machine Learning & Explainable AI Business Entity Resolution Platform**

EntityLens AI is an end-to-end, production-style Entity Resolution application designed to resolve ambiguous, noisy business records across disparate corporate datasets. It links records from secondary sources (Target Datasets `Source 2` and `Source 3`) back to a central master directory (Reference Dataset `Source 1`) using sub-linear TF-IDF character n-gram blocking, string and token similarity features, a LightGBM gradient-boosted decision tree classifier, and a transparent hybrid decision layer.

---

## 1. Problem Statement

Enterprises frequently ingest customer, vendor, and partner registries from multiple external and legacy databases. In real-world enterprise environments:
- Company names suffer from typographical errors, abbreviations (e.g. *Mfg* vs. *Manufacturing*, *Tech* vs. *Technologies*), and corporate suffix variations.
- Addresses vary in formatting, missing unit numbers, or distinct street abbreviations.
- Datasets lack unified global identifiers, preventing standard relational SQL joins.
- Manual verification of $\mathcal{O}(N \times M)$ pairwise combinations is computationally infeasible.

The task is to determine whether records in Target Source 2 or Source 3 represent the same real-world business entity as a Reference Source 1 record, while avoiding false linkages and providing transparent decision evidence.

---

## 2. Proposed Solution

EntityLens AI resolves records through a multi-stage ML architecture:
1. **Sub-linear Blocking & Candidate Generation:** Utilizes character 3-gram and 4-gram TF-IDF vectorization with cosine similarity to retrieve the Top-20 most plausible candidates per reference entity in milliseconds, reducing candidate comparisons from millions to a small candidate pool.
2. **Deterministic Pairwise Feature Engineering:** Extracts 7 core linguistic, token-level, and geographical features using RapidFuzz (`name_ratio`, `name_token_set_ratio`, `name_token_sort_ratio`, `address_ratio`, `address_token_set_ratio`, `character_similarity`, `country_match`).
3. **Calibrated Gradient-Boosted Classifier:** A LightGBM binary classifier trained on pairwise candidate matches predicts the probability $P(\text{Match} = 1)$.
4. **Hybrid Decision Layer:** Enforces 4 business validation rules to prevent false positives:
   - **Probability Threshold:** $P \ge 0.20$
   - **Margin Gap:** Gap to second-best candidate $\ge 0.12$
   - **Similarity Floor:** Token set similarity $\ge 65.0\%$
   - **Reciprocal Verification:** Target candidate must also select Source 1 in its top reciprocal candidate list.
5. **Interactive UI & Explainable AI (Streamlit):** Web dashboard allowing live CSV/TSV uploads, instant ML inference, interactive candidate inspection, decision breakdown explanations, and standard challenge downloads.

---

## 3. System Architecture

```text
Target Sources (S2, S3) + Reference (S1)
                  ↓
       [Input File Validation]
  (Checks schema, duplicates, encoding)
                  ↓
    [TF-IDF Character N-Gram Blocking]
       (Retrieves Top-K Candidates)
                  ↓
       [Pairwise Feature Extraction]
  (RapidFuzz token/character ratios + Country)
                  ↓
     [LightGBM Tree-Based Inference]
   (Predicts pairwise match probability)
                  ↓
        [Hybrid Decision Engine]
  ├─ Probability Check (≥ 0.20)
  ├─ Margin Gap Check (≥ 0.12)
  ├─ Similarity Floor Check (≥ 65.0%)
  └─ Reciprocal Graph Verification
                  ↓
       [Decision Transparency Layer]
  (Produces Accepted / Rejected notes)
                  ↓
     [Interactive Streamlit Frontend]
  (Overview · Upload & Match · Match Explorer · Insights)
```

---

## 4. Tech Stack

- **Frontend & Presentation:** Streamlit (v1.40+) with custom responsive vanilla CSS tokens.
- **Machine Learning & Boosting:** LightGBM (v4.5+), Scikit-Learn (v1.5+).
- **String Similarity & NLP:** RapidFuzz (v3.9+).
- **Data Engineering:** Pandas (v2.2+), NumPy (v1.26+).
- **Automated Testing:** Pytest (v9.1+) with 69 comprehensive test cases.

---

## 5. Project Folder Structure

```text
EntityLensAI/
├── .streamlit/
│   └── config.toml                  # Streamlit server & theme configuration
├── dataset/
│   ├── train/                       # 2,000 reference entities (training & validation)
│   │   ├── train_source1.tsv
│   │   ├── train_source2.tsv
│   │   ├── train_source3.tsv
│   │   └── train_ground_truth.tsv
│   └── test/                        # 500 reference entities (held-out evaluation)
│       ├── test_source1.tsv
│       ├── test_source2.tsv
│       ├── test_source3.tsv
│       └── test_ground_truth.tsv
├── output/
│   ├── entity_resolution_model.pkl  # Trained production LightGBM model artifact
│   ├── benchmark_results.csv        # Multi-model benchmarking metrics
│   ├── benchmark_summary.json       # Benchmark run metadata & parameters
│   ├── hybrid_error_analysis.csv    # False-negative rejection breakdown
│   ├── ablation_results.csv         # Decision rule ablation metrics
│   ├── feature_experiment_results.csv # 7-feature vs 12-feature comparisons
│   ├── robustness_results.csv       # Synthetic perturbation test results
│   ├── matching_results.tsv         # Challenge-compatible output format
│   └── candidate_pairs.tsv          # Generated candidate pairs
├── src/
│   ├── app.py                       # (symlink/reference)
│   ├── baseline.py                  # Heuristic baseline matcher
│   ├── benchmark_models.py          # Reproducible model benchmark suite
│   ├── candidate_generation.py      # TF-IDF blocking and retrieval
│   ├── evaluate.py                  # Micro & macro metric calculation
│   ├── experiments.py               # Ablations, error analysis & perturbations
│   ├── explainability.py            # Decision breakdown and transparent reasons
│   ├── feature_engineering.py       # Pairwise similarity feature calculation
│   ├── generate_synthetic_data.py   # Deterministic synthetic data generator
│   ├── inspect_dataset.py           # Quick CLI audit tool
│   ├── matching_engine.py           # LightGBM scoring & hybrid decision rules
│   ├── predict.py                   # Reusable inference backend pipeline
│   ├── run_pipeline.py              # End-to-end 7-phase CLI pipeline runner
│   └── train_model.py               # LightGBM model training & serialization
├── tests/                           # 9 test suites (69 automated tests)
│   ├── test_app_upload_validation.py
│   ├── test_benchmark_models.py
│   ├── test_dynamic_results_and_explorer.py
│   ├── test_execution_reliability.py
│   ├── test_experiments_optimization.py
│   ├── test_explainability_transparency.py
│   ├── test_inference_pipeline.py
│   ├── test_matching_pipeline.py
│   └── test_ui_inference_connection.py
├── app.py                           # Main Streamlit web application
├── requirements.txt                 # Pinned dependencies
├── DEMO_GUIDE.md                    # 5-minute presentation demonstration script
└── README.md                        # Project documentation
```

---

## 6. Installation & Local Launch

### Step 1: Open PowerShell in Project Directory
```powershell
cd "d:\EntityLensAI (2)\EntityLensAI\EntityLensAI"
```

### Step 2: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 3: Run the Test Suite
```powershell
python -m pytest -v
```
*(All 69 automated tests should pass.)*

### Step 4: Launch the Streamlit Web Application
```powershell
python -m streamlit run app.py
```
If port 8501 is occupied by another application, launch on a custom port:
```powershell
python -m streamlit run app.py --server.port=8502
```

### Step 5: Access the Web Application
Open your browser to:
[http://localhost:8501](http://localhost:8501)

### Step 6: Stop the Application
Press `Ctrl + C` in the PowerShell terminal to terminate the server.

---

## 7. Input Dataset Schema & Sample Format

All uploaded files (CSV or TSV) must include the following 4 required headers:

| Column Name | Type | Description | Example |
|---|---|---|---|
| `entity_id` | String | Unique identifier (arbitrary IDs, UUIDs, or codes) | `S1_00001` or `CORP-921` |
| `business_name` | String | Registered or operational business name | `Sunrise Point Manufacturing` |
| `business_address`| String | Full or partial street address | `123 Orchard Road, Singapore` |
| `country` | String | Operating jurisdiction/country | `Singapore` |

### Sample CSV Content
```csv
entity_id,business_name,business_address,country
C1,Acme Corporation,100 Market Street,United States
C2,Vertex Solutions Pte Ltd,12 Marina Boulevard,Singapore
C3,Greenfield Logistics,75 Industrial Way,Australia
```

---

## 8. How to Run Entity Resolution & Interpret Results

1. **Navigate to "Upload & Match":**
   - Upload `Source 1 (Reference)`, `Source 2 (Target)`, and `Source 3 (Target)` files.
   - You can use the provided sample test files from `dataset/test/`.
2. **Review Validation Status:**
   - The UI automatically checks for missing required columns, duplicate entity IDs, and ID collisions.
3. **Execute Live Inference:**
   - Click the green **Run Entity Resolution** button.
   - Watch the 6-stage execution stepper (validation $\to$ blocking $\to$ features $\to$ LightGBM inference $\to$ decision rules $\to$ results).
4. **Inspect in Match Explorer:**
   - Filter candidates by *All candidates*, *Accepted only*, *Rejected only*, or *Review-worthy*.
   - Review transparent pass/fail condition flags: Probability Check, Margin Gap Check, Name Similarity Check, and Reciprocal Check.
5. **Download Results:**
   - `matching_results.tsv` / `.csv`: Official challenge-compatible output.
   - `decision_breakdown.tsv` / `.csv`: Full granular explainability report with explicit rejection causes.

---

## 9. Benchmark Comparison

*Evaluated on the held-out test split (500 reference entities, 20,000 candidate pairs, seed = 42)*

| Model | Precision | Recall | $F_{0.5}$ | Macro $F_{0.5}$ | Candidate Recall | Time |
|---|---|---|---|---|---|---|
| **RapidFuzz Rule Baseline** | 0.9922 | 0.7859 | 0.9427 | 0.8629 | 0.9963 | 0.56s |
| **Logistic Regression** | 0.9975 | 0.9926 | 0.9965 | 0.9962 | 0.9963 | 0.57s |
| **LightGBM (Raw Probability)** | 0.9975 | 0.9950 | 0.9970 | 0.9969 | 0.9963 | 0.61s |
| **EntityLens Hybrid (Deployed)** | **1.0000** | 0.8032 | 0.9533 | 0.8760 | 0.9963 | 0.71s |
| **Optimized Hybrid (Experimental)** | **1.0000** | **0.9938** | **0.9988** | **0.9967** | 0.9963 | 0.72s |

---

## 10. Authentication Assessment & Security

> [!NOTE]
> **Authentication Status:** EntityLens AI currently has **no login/signup system**.

- **For College Demonstrations:** Local access without authentication is ideal for fast, zero-friction demonstration.
- **For Enterprise Production:** Hosting an entity resolution application publicly without access controls creates risks regarding confidential business data exposure.
- **Recommended Future Implementation:**
  - Implement authentication via OAuth 2.0 / OpenID Connect (e.g. Auth0, Google Workspace, Azure AD) or Streamlit-Authenticator with bcrypt password hashing.
  - Store multi-tenant user sessions and uploaded data in segregated, encrypted S3 buckets with time-limited signed URLs.

---

## 11. Deployment Readiness (Streamlit Community Cloud)

EntityLens AI is fully structured for zero-configuration deployment to **Streamlit Community Cloud**:
1. All dependencies are pinned in `requirements.txt`.
2. All file paths use relative path resolution via `Path(__file__).resolve().parent`.
3. The serialized model artifact (`output/entity_resolution_model.pkl`) is lightweight (~350 KB) and git-friendly.
4. Total memory consumption during 20,000 pair inference is ~85 MB, well within Streamlit Cloud's 1 GB free container limit.

### Step-by-Step Public Deployment Guide
1. Push the code repository to GitHub (ensure `output/entity_resolution_model.pkl` is committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**.
4. Select your repository, branch (`main`), and set the main file path to:
   ```text
   EntityLensAI/app.py
   ```
5. Click **Deploy**. The application will automatically install dependencies from `requirements.txt` and launch with a public `.streamlit.app` URL.

---

## 12. Verification & Checksum Integrity

The production model artifact is verified with SHA256 integrity:
- **Model Checksum:** `fa88c5ae1aaeab4b93983d35f3de16666017d1b8a877181a330b3ff1cd89828f`
- **Output Schema:** Tab-separated `source1_entity_id`, `matched_entity_ids` (strictly matching challenge specification).
