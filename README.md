<div align="center">

# 🧹 Data Cleanser
### Healthcare Data Preprocessing & Feature Engineering

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

<br/>

> **A professional-grade data preprocessing pipeline for healthcare patient records.**  
> Designed to clean, impute, and transform raw medical data into a machine-learning-ready dataset for heart disease risk prediction.

<br/>

---

</div>

## 📖 Table of Contents

- [🎯 Project Overview](#-project-overview)
- [📊 Dataset Description](#-dataset-description)
- [🔬 Part A — Missing Value Handling](#-part-a--missing-value-handling)
- [📈 Part B — Outlier Detection & Treatment](#-part-b--outlier-detection--treatment)
- [✅ Part C — Final Clean Dataset](#-part-c--final-clean-dataset)
- [⚡ Key Features & Advantages](#-key-features--advantages)
- [🛠️ Tools & Technologies](#%EF%B8%8F-tools--technologies)
- [📁 Project Structure](#-project-structure)
- [🚀 How to Run](#-how-to-run)
- [📊 Results Summary](#-results-summary)
- [🎓 Learning Outcomes](#-learning-outcomes)

---

## 🎯 Project Overview

You are working as a **Data Analyst for a healthcare company**. The company has received patient health records containing missing values and outliers caused by inconsistent reporting and measurement errors.

The goal of this project is to **clean and prepare the dataset** using industry-standard preprocessing techniques so it becomes suitable for predicting **heart disease risk** using machine learning models.

This project covers the complete preprocessing pipeline — from raw, dirty data all the way to a fully cleaned, ML-ready dataset — using **six imputation strategies** and **four outlier handling methods**.

```
🩺 Raw Patient Records  ──►  🧹 Data Cleanser Pipeline  ──►  🤖 ML-Ready Dataset
       (Dirty)                  (Impute + Outlier Treatment)        (Clean)
```

---

## 📊 Dataset Description

The dataset contains **500 synthetic patient health records** with demographic and medical attributes designed to simulate real-world data quality issues.

| 🏷️ Field | 📋 Type | 📝 Description | ⚠️ Known Issues |
|---|---|---|---|
| `patient_id` | String | Unique patient identifier | ✅ No issues |
| `age` | Integer | Patient age in years | ❌ Missing values (~7%) |
| `gender` | Categorical | Male / Female | ❌ Missing values (~6%) |
| `region` | Categorical | North / South / East / West | ❌ Missing values (~8%) |
| `bmi` | Float | Body Mass Index (kg/m²) | ❌ Missing + Outliers |
| `blood_pressure` | Float | Systolic blood pressure (mmHg) | ❌ Extreme high outliers |
| `cholesterol` | Float | Cholesterol level (mg/dL) | ❌ Missing + Outliers |
| `glucose` | Float | Fasting glucose level (mg/dL) | ❌ Missing + Spike outliers |
| `disease_risk` | Binary (0/1) | 0 = Low Risk, 1 = High Risk | ✅ Target variable — intact |

### 📉 Missing Value Summary (Raw Data)

| Column | Missing Count | Missing % |
|---|---|---|
| `bmi` | 49 | 9.8% |
| `cholesterol` | 45 | 9.0% |
| `region` | 40 | 8.0% |
| `glucose` | 39 | 7.8% |
| `age` | 35 | 7.0% |
| `gender` | 30 | 6.0% |

---

## 🔬 Part A — Missing Value Handling

Six different imputation strategies are applied, compared, and evaluated to identify the most effective approach.

### 1️⃣ Simple Imputer — Numerical (BMI)

Replaces missing BMI values using either the **mean** or **median** of available values.

- 📌 **Mean Imputation** — Best when data is normally distributed with no extreme outliers
- 📌 **Median Imputation** — More robust when outliers exist; preferred for skewed distributions
- 💡 **Use Case** — Quick baseline imputation; effective for single-column numerical data

---

### 2️⃣ Simple Imputer — Categorical (Region)

Fills missing `region` values with the **most frequent category** (mode).

- 📌 Preserves the natural class distribution of the data
- 📌 Works best when missingness is low (under 10%)
- 💡 **Use Case** — Nominal categorical columns with a clear dominant category

---

### 3️⃣ Most Frequent Imputation (Gender)

Fills missing `gender` values using the **most common category** in the dataset.

- 📌 Maintains majority patterns without introducing artificial values
- 📌 Simple, fast, and interpretable
- 💡 **Use Case** — Binary or low-cardinality categorical columns

---

### 4️⃣ Missing Indicator + Random Sample Imputation

Two-step approach combining a **binary flag column** with **random sampling** from observed values.

- 📌 **Step 1** — Creates a new binary column (e.g., `bmi_missing`) marking which rows were imputed
- 📌 **Step 2** — Fills missing values by randomly sampling from the non-null observed distribution
- 📌 Preserves the empirical distribution better than mean/median
- 📌 The indicator column allows ML models to learn from the missingness pattern itself
- 💡 **Use Case** — When missingness itself carries signal for the target variable

---

### 5️⃣ KNN Imputer — Multivariate (k=5)

Uses **K-Nearest Neighbors** to impute missing values based on the similarity of surrounding patients.

- 📌 Considers relationships between multiple features simultaneously
- 📌 A patient with missing BMI is imputed using the average BMI of 5 most similar patients
- 📌 More accurate than single-column methods for correlated features
- 📌 Computationally heavier but significantly more precise
- 💡 **Use Case** — Datasets where features are correlated (age, BMI, glucose often co-vary)

---

### 6️⃣ MICE — Iterative Imputer ⭐ *Best Strategy*

**Multivariate Imputation by Chained Equations** — models each feature as a function of all others and iterates until convergence.

- 📌 Most statistically rigorous imputation method available
- 📌 Each column with missing data is imputed by a regression model using other columns as predictors
- 📌 Iterates multiple times (max_iter=10) to refine estimates
- 📌 Handles multiple columns with missing values simultaneously
- 📌 Lowest distributional shift — preserves original feature means and relationships
- 💡 **Use Case** — Complex, multi-column missing data in ML-critical pipelines

> 🏆 **MICE was selected as the final imputation strategy** for the cleaned dataset due to its superior accuracy and minimal distributional distortion.

---

## 📈 Part B — Outlier Detection & Treatment

Four methods are applied to detect and handle extreme values across `bmi`, `blood_pressure`, `cholesterol`, and `glucose`.

### 1️⃣ Z-Score Method

Identifies outliers as values where the absolute Z-score exceeds **3 standard deviations** from the mean.

- 📌 Formula: `|z| = |(x - μ) / σ| > 3`
- 📌 Effective for normally distributed data
- 📌 **27 rows removed** from the 500-record dataset
- ⚠️ **Limitation** — Assumes Gaussian distribution; sensitive to existing outliers in mean/std calculation
- 💡 **Use Case** — Cholesterol and glucose Z-score detection

---

### 2️⃣ IQR Method — Interquartile Range

Flags outliers as values falling **below Q1 − 1.5×IQR** or **above Q3 + 1.5×IQR**.

- 📌 Completely distribution-free — works on skewed data
- 📌 More aggressive than Z-score; **56 rows removed**
- 📌 Bounds are computed independently per column
- ⚠️ **Limitation** — May remove legitimate edge patients (e.g., elderly with naturally high BP)
- 💡 **Use Case** — BMI and non-normal feature distributions

---

### 3️⃣ Percentile Capping (1st – 99th)

Clips all values below the **1st percentile** or above the **99th percentile** to those boundary values.

- 📌 Caps extremes without removing any rows — full 500-record sample retained
- 📌 Reduces influence of extreme values while preserving data volume
- 📌 Applied using `df.clip(lower=p01, upper=p99)`
- ⚠️ **Limitation** — Can slightly distort the distribution tails
- 💡 **Use Case** — When preserving sample size is critical

---

### 4️⃣ Winsorization ⭐ *Best Outlier Method*

Replaces extreme values with the nearest boundary value at a **1%–99% limit**, using `scipy.stats.mstats.winsorize`.

- 📌 Caps, not removes — all 500 rows are retained
- 📌 Smoothly limits the influence of outliers without data loss
- 📌 More principled than simple clipping — respects the statistical bounds
- 📌 Compatible with all downstream ML algorithms
- 📌 BMI range reduced from `[4.0, 72.0]` → `[12.8, 39.8]` — realistic clinical range
- 💡 **Use Case** — Final preprocessing step before ML model training

> 🏆 **Winsorization was chosen as the final outlier treatment** because it eliminates extreme influence while preserving the full dataset.

### 📊 Shape Comparison: Before vs After Outlier Treatment

| Method | Rows Retained | Rows Lost | Sample Preserved |
|---|---|---|---|
| Original | 500 | — | 100% |
| Z-Score Removal | 473 | 27 | 94.6% |
| IQR Removal | 444 | 56 | 88.8% |
| Percentile Capping | 500 | 0 | ✅ 100% |
| **Winsorization** | **500** | **0** | ✅ **100%** |

---

## ✅ Part C — Final Clean Dataset

The final cleaned dataset combines the best strategies from Parts A and B into a single production-ready pipeline.

### 🔄 Final Pipeline Steps

```
Step 1 ──► Categorical Imputation   (gender, region → Most Frequent)
Step 2 ──► Numerical Imputation     (age, bmi, cholesterol, glucose → MICE)
Step 3 ──► Outlier Treatment        (bmi, blood_pressure, cholesterol, glucose → Winsorization)
Step 4 ──► Export                   (patient_health_clean.csv)
```

### 📋 Final Dataset Statistics

| Metric | Before Cleaning | After Cleaning |
|---|---|---|
| Total Rows | 500 | ✅ 500 |
| Missing Values | 238 | ✅ 0 |
| BMI Range | 4.0 – 72.0 | ✅ 12.8 – 39.8 |
| Glucose Max | 550.0 mg/dL | ✅ 266.9 mg/dL |
| Cholesterol Max | 480.0 mg/dL | ✅ 266.9 mg/dL |
| Target Intact | ✅ Yes | ✅ Yes |

---

## ⚡ Key Features & Advantages

### 🌟 Features

| Feature | Description |
|---|---|
| 🔍 **Automated Missing Value Detection** | Generates a complete report showing missing count and percentage per column |
| 🧠 **6 Imputation Strategies** | Covers simple, multivariate, and advanced ML-based methods |
| 📏 **4 Outlier Detection Methods** | Z-Score, IQR, Percentile, and Winsorization — all compared side by side |
| 📊 **Visual Reporting** | 8-panel diagnostic chart covering distributions, correlations, and outlier maps |
| 🔗 **Missing Indicator Encoding** | Preserves missingness signal as binary features for downstream models |
| 🔄 **Reproducible Pipeline** | Fixed `random_state=42` ensures identical results across runs |
| 💾 **Clean CSV Export** | Outputs ML-ready `patient_health_clean.csv` with zero nulls verified |
| 🩺 **Healthcare Context** | Domain-specific thresholds and clinical realism built into the pipeline |

### 🏆 Advantages

| Advantage | Impact |
|---|---|
| ✅ **Zero Data Loss** | Final dataset retains all 500 rows — no patients dropped |
| ✅ **Distribution Preserved** | MICE + Winsorization maintain original statistical structure |
| ✅ **ML-Ready Output** | No nulls, no extreme outliers, correct dtypes — plug-and-play for any classifier |
| ✅ **Comparison Framework** | Multiple strategies run in parallel, enabling evidence-based method selection |
| ✅ **Modular Design** | Each technique is self-contained and independently reproducible |
| ✅ **Categorical Handling** | Gender and region properly treated — not ignored or dropped |
| ✅ **Target Variable Protected** | `disease_risk` is never touched during any preprocessing step |
| ✅ **Clinically Realistic** | Outlier bounds align with real medical value ranges for BMI, BP, glucose |

---

## 🛠️ Tools & Technologies

| 🔧 Tool | 🔖 Version | 📋 Purpose |
|---|---|---|
| 🐍 **Python** | 3.10+ | Core programming language |
| 🐼 **Pandas** | 2.0+ | Data manipulation and analysis |
| 🔢 **NumPy** | 1.24+ | Numerical computing |
| 🤖 **Scikit-learn** | 1.3+ | SimpleImputer, KNNImputer, IterativeImputer |
| 📐 **SciPy** | 1.10+ | Z-score calculation, Winsorization |
| 📊 **Matplotlib** | 3.7+ | Visualization and charting |
| 🎨 **Seaborn** | 0.12+ | Correlation heatmap and statistical plots |
| 📓 **Jupyter Notebook** | 6.5+ | Interactive development environment |

---

## 📁 Project Structure

```
📦 Data-Cleanser/
│
├── 📓 Data_Cleanser.ipynb          ← Main Jupyter Notebook (all 3 parts)
├── 📂 data/
│   ├── 🗃️  patient_health_raw.csv      ← Original synthetic dataset (with issues)
│   └── ✅  patient_health_clean.csv    ← Final cleaned ML-ready dataset
│
├── 📂 outputs/
│   └── 📊  preprocessing_report.png   ← 8-panel diagnostic visualisation
│
└── 📄 README.md                    ← This file
```

---

## 🚀 How to Run

### 📋 Prerequisites

Ensure Python 3.10+ is installed, then install all required libraries:

```
pip install pandas numpy scikit-learn scipy matplotlib seaborn
```

### ▶️ Option 1 — Jupyter Notebook (Recommended)

Open `Data_Cleanser.ipynb` in Jupyter and run all cells top to bottom:

```
jupyter notebook Data_Cleanser.ipynb
```

### ▶️ Option 2 — Python Script

Run the complete pipeline directly from the terminal:

```
python patient_health_preprocessing.py
```

### 📤 Output Files Generated

After running, the following files will be produced:

- `patient_health_raw.csv` — The generated synthetic dataset with injected issues
- `patient_health_clean.csv` — Final cleaned dataset (0 missing values)
- `preprocessing_report.png` — Full diagnostic visualisation report

---

## 📊 Results Summary

### 🧪 Imputation Strategy Winner

| Strategy | Accuracy | Speed | Multi-column | Verdict |
|---|---|---|---|---|
| Simple Mean/Median | ⭐⭐⭐ | ⚡ Fast | ❌ No | Baseline only |
| Most Frequent | ⭐⭐⭐ | ⚡ Fast | ❌ No | Good for categoricals |
| Random Sample | ⭐⭐⭐ | ⚡ Fast | ✅ Partial | Distribution-preserving |
| KNN Imputer | ⭐⭐⭐⭐ | 🐢 Slow | ✅ Yes | Great for correlated data |
| **MICE** | ⭐⭐⭐⭐⭐ | 🐢 Slow | ✅ Yes | 🏆 **Best Overall** |

### 🚨 Outlier Method Winner

| Method | Rows Lost | Preserves Shape | Robust to Skew | Verdict |
|---|---|---|---|---|
| Z-Score | 27 | ❌ No | ❌ No | Good for Gaussian data |
| IQR | 56 | ❌ No | ✅ Yes | Aggressive removal |
| Percentile Clip | 0 | ✅ Yes | ✅ Yes | Simple capping |
| **Winsorization** | **0** | ✅ Yes | ✅ Yes | 🏆 **Best Overall** |

---

## 🎓 Learning Outcomes

By completing this project, you will have demonstrated the ability to:

- 🔍 **Analyse** missing data patterns and generate a structured summary report
- 🧠 **Implement** six imputation strategies from simple mean-fill to advanced MICE
- 📏 **Apply** four outlier detection techniques with before/after comparison
- 📊 **Visualise** data quality changes using diagnostic plots and heatmaps
- 🏆 **Evaluate** and justify which preprocessing method is most suitable
- 💾 **Deliver** a production-ready cleaned dataset with verified zero missing values
- 🤖 **Prepare** healthcare data suitable for heart disease risk classification models

---

## 👨‍💻 Author

<div align="center">

<img src="https://avatars.githubusercontent.com/u/00000000?v=4" width="100" height="100" style="border-radius: 50%;" alt="Author Avatar"/>

### **Ayush Isamaliya**
*Data Science  & Aspiring ML Engineer*

</div>

---

---

### 🌐 Connect With Me

<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-your--username-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/isamaliya16)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Your%20Name-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/ayush-isamaliya-686533312/)

</div>

---
*"Data are just summaries of thousands of stories — tell a few of those stories to help make the data meaningful."*
**— Chip & Dan Heath**

---


**Made with ❤️ for Healthcare Data Science**
*Clean data is the foundation of trustworthy AI in medicine.*

---

</div>
