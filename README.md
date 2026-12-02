# Parkinson's Disease (PD) Classification

## Objective

Develop a reproducible supervised learning pipeline to distinguish between patients with **Parkinson's Disease (`PD`)** and healthy control subjects (`Control`) using **753** biomedical and acoustic features (**756 records** across **252 patients**, 3 instances per subject). The project addresses class imbalance (~3:1), high dimensionality ($p \approx n$), and patient-grouped cross-validation (`GroupKFold`) to prevent data leakage.

### Repository Structure

```text
├── README.md           # Objective, setup, commands, and description of results
├── requirements.txt    # Environment dependencies and versions
├── src/                # [Pending] Unified script to run the pipeline and save outputs to results/
├── notebooks/          # Initial exploratory data analysis (eda_parkinson.ipynb)
├── data/               # Raw dataset and preprocessing scripts
├── results/            # Auto-generated metrics, plots, and tables
└── report/             # Report source files and compiled PDF
```

---

## Setup

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone [https://github.com/](https://github.com/)<username>/<repository>.git
   cd <repository>
   ```

2. Create and activate a Python 3 virtual environment:
   ```bash
   python -m venv venv
   # source venv/bin/activate      # Linux/macOS
   # venv\Scripts\activate         # Windows
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Commands

* **Run the full pipeline (`src/` — *in progress*):**
  ```bash
  python src/main.py
  ```

---

## Description of Results

### Exploratory Data Analysis (EDA) Findings
* **Class imbalance:** 74.6% `PD` instances (188 patients) vs. 25.4% `Control` (64 patients), requiring evaluation metrics such as **F1-score**, **ROC-AUC**, and **PR-AUC**.
* **Sex distribution:** Higher proportion of male patients in the `PD` group, whereas the `Control` group exhibits a more balanced distribution between sexes.
* **Dimensionality reduction (PCA):** The first two principal components explain **22.35%** of the total variance (**PC1: 12.97%**, **PC2: 9.38%**) with substantial class overlap, indicating the need for nonlinear models or higher-dimensional representations.
* **Collinearity:** Only **1.34%** of feature pairs exhibit strong linear correlation ($|r| > 0.80$), with most Pearson correlation coefficients centered near $r = 0$.

### Artifacts Generated in `results/`
Once the script in `src/` is executed, the following outputs will be automatically saved to `results/`:
* **Figures:** Class and sex distributions, PCA projection and cumulative explained variance, correlation distribution, confusion matrices, and ROC / Precision-Recall curves.
* **Tables & metrics:** Dataset summary statistics and model performance comparison (mean and standard deviation across folds).