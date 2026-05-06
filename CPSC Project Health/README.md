# Quantified Self: Apple Health Activity Analysis

**CPSC 222 – Introduction to Data Science, Spring 2025**  
**Author:** Alma

---

## Project Overview

This project analyzes three years of personal Apple Health data (January 2023 – April 2026) to explore how my physical activity patterns have changed over time. Using daily step counts, calorie burn, gait metrics, and headphone audio exposure, I compare a "Past" era (2023–2024) against a "Present" era (2025–2026) through exploratory analysis, hypothesis testing, and machine learning classification.

**Research Question:** Can a classifier predict whether a given day belongs to my Past or Present era based solely on health and calendar features?

---

## Repository Structure

```
quantified-self/
│
├── QuantifiedSelf_AppleHealth.ipynb   # Main Jupyter Notebook (report + code)
├── utils.py                           # Utility functions (parsing, EDA, ML)
│
├── data/
│   ├── daily_health.csv               # Parsed & aggregated Apple Health data
│   ├── calendar_features.csv          # Day-of-week / season feature table
│   └── apple_health_export/           # Raw export from Apple Health app
│       └── export.xml                 # (167 MB — may be gitignored if large)
│
├── output/                            # Generated figures saved by the notebook
│   ├── steps_over_time.png
│   ├── era_boxplots.png
│   ├── heatmap_steps.png
│   ├── monthly_trends.png
│   ├── activity_distribution.png
│   ├── correlation_heatmap.png
│   ├── knn_tuning.png
│   ├── decision_tree.png
│   ├── feature_importance.png
│   ├── confusion_knn.png
│   └── confusion_decision_tree.png
│
└── README.md
```

---

## Dataset

| Table | Source | Rows | Key Attributes |
|---|---|---|---|
| `daily_health.csv` | Apple Health `export.xml` | 1,205 | steps, active_calories, basal_calories, distance_mi, flights_climbed, headphone_db, walking_speed, step_length_in, walking_asymmetry |
| `calendar_features.csv` | Derived from dates | 1,205 | day_of_week, is_weekend, season, month, year |

**How to get your own data:**  
1. Open the iPhone **Health** app  
2. Tap your profile picture → **Export All Health Data**  
3. Extract the ZIP and place `export.xml` in `data/apple_health_export/`  
4. Run the parsing cell in the notebook to regenerate `daily_health.csv`

---

## How to Run

### Requirements

```
Python 3.12 (Anaconda Distribution recommended)
jupyter
pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
```

### Running the Notebook

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/quantified-self.git
cd quantified-self

# Launch Jupyter
jupyter lab
```

Open `QuantifiedSelf_AppleHealth.ipynb` and run all cells top-to-bottom.

> **Note:** The first parsing cell reads `export.xml` and can take ~30 seconds on the 167 MB file. Subsequent runs load from the pre-parsed CSV and are fast.

---

## Key Findings

*(To be filled in after running the notebook)*

- Daily step count **[increased / decreased / stayed consistent]** from the Past to Present era (t-test, p = ?)
- Weekend steps were **[higher / lower]** than weekday steps (Mann-Whitney U, p = ?)
- kNN achieved **?%** accuracy; Decision Tree achieved **?%** accuracy
- Most important features: **[top features from importance plot]**

---

## Hypotheses Tested

| # | Hypothesis | Test Used |
|---|---|---|
| H1 | Mean daily steps differ between Past and Present | Independent t-test |
| H2 | Weekend steps differ from weekday steps | Mann-Whitney U |
| H3 | Active calorie burn differs between eras | Independent t-test |
| H4 | Headphone audio exposure differs between eras | Independent t-test |

---

## AI Tools Used

Claude (Anthropic) was used to assist with project scaffolding, code structure, and narrative drafting. All code was reviewed, understood, and adapted by the student. Final implementations represent the student's own work.

---

## Sources

- Apple Health data: personal export, April 2026
- Apple HealthKit documentation: https://developer.apple.com/documentation/healthkit
- scikit-learn: https://scikit-learn.org/stable/
- pandas: https://pandas.pydata.org/docs/
- seaborn: https://seaborn.pydata.org/
