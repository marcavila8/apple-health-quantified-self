"""
utils.py
Utility functions for the Quantified Self: Apple Health Analysis project.
CPSC 222 - Spring 2026
Author: Marc
"""

import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from collections import defaultdict

# ── Aesthetic settings ──────────────────────────────────────────────────────
PALETTE = ["#3A86FF", "#FF006E", "#FB5607", "#8338EC", "#06D6A0"]
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({
    "figure.facecolor": "#F8F9FA",
    "axes.facecolor":   "#F8F9FA",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "font.family":      "DejaVu Sans",
    "figure.dpi":       120,
})


# ── 1. DATA LOADING ──────────────────────────────────────────────────────────

METRIC_MAP = {
    "HKQuantityTypeIdentifierStepCount":                  "steps",
    "HKQuantityTypeIdentifierActiveEnergyBurned":         "active_calories",
    "HKQuantityTypeIdentifierBasalEnergyBurned":          "basal_calories",
    "HKQuantityTypeIdentifierDistanceWalkingRunning":     "distance_mi",
    "HKQuantityTypeIdentifierFlightsClimbed":             "flights_climbed",
    "HKQuantityTypeIdentifierHeadphoneAudioExposure":     "headphone_db",
    "HKQuantityTypeIdentifierWalkingSpeed":               "walking_speed",
    "HKQuantityTypeIdentifierWalkingStepLength":          "step_length_in",
    "HKQuantityTypeIdentifierWalkingAsymmetryPercentage": "walking_asymmetry",
}

SUM_COLS  = ["steps", "active_calories", "basal_calories", "distance_mi", "flights_climbed"]
MEAN_COLS = ["headphone_db", "walking_speed", "step_length_in", "walking_asymmetry"]


def parse_health_xml(xml_path: str) -> pd.DataFrame:
    """
    Parse Apple Health export.xml and return a daily-aggregated DataFrame.

    Parameters
    ----------
    xml_path : str
        Path to export.xml from the Apple Health archive.

    Returns
    -------
    pd.DataFrame
        One row per calendar day with aggregated health metrics.
    """
    records = defaultdict(lambda: defaultdict(list))

    for event, elem in ET.iterparse(xml_path, events=["end"]):
        if elem.tag == "Record":
            rtype = elem.attrib.get("type", "")
            if rtype in METRIC_MAP:
                date = elem.attrib.get("startDate", "")[:10]
                val  = float(elem.attrib.get("value", 0))
                records[date][METRIC_MAP[rtype]].append(val)
            elem.clear()

    rows = []
    for date, metrics in records.items():
        row = {"date": date}
        for col in SUM_COLS:
            row[col] = sum(metrics.get(col, [0]))
        for col in MEAN_COLS:
            vals = metrics.get(col, [])
            row[col] = float(np.mean(vals)) if vals else np.nan
        rows.append(row)

    df = (pd.DataFrame(rows)
            .sort_values("date")
            .reset_index(drop=True))
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_health_csv(path: str) -> pd.DataFrame:
    """Load pre-parsed daily health CSV and parse date column."""
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def build_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a calendar/day-of-week feature table from the dates in df.

    Parameters
    ----------
    df : pd.DataFrame  Must contain a 'date' column (datetime).

    Returns
    -------
    pd.DataFrame  Calendar features keyed on date.
    """
    cal = pd.DataFrame({"date": df["date"]})
    cal["day_of_week"]  = cal["date"].dt.day_name()
    cal["day_num"]      = cal["date"].dt.dayofweek
    cal["is_weekend"]   = cal["day_num"].isin([5, 6]).astype(int)
    cal["month"]        = cal["date"].dt.month
    cal["month_name"]   = cal["date"].dt.month_name()
    cal["season"]       = cal["month"].map({
        12: "Winter", 1: "Winter",  2: "Winter",
         3: "Spring", 4: "Spring",  5: "Spring",
         6: "Summer", 7: "Summer",  8: "Summer",
         9: "Fall",  10: "Fall",   11: "Fall",
    })
    cal["year"] = cal["date"].dt.year
    return cal


def merge_health_calendar(health_df: pd.DataFrame,
                          calendar_df: pd.DataFrame) -> pd.DataFrame:
    """
    Inner-join the daily health metrics with calendar features on 'date'.

    Returns
    -------
    pd.DataFrame  Merged dataset ready for analysis.
    """
    merged = health_df.merge(calendar_df, on="date", how="inner")
    return merged


# ── 2. DATA PREPARATION ──────────────────────────────────────────────────────

def summarize_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame showing missing value counts and percentages."""
    missing = df.isnull().sum()
    pct     = (missing / len(df) * 100).round(2)
    return pd.DataFrame({"missing_count": missing,
                         "missing_pct":   pct})[missing > 0]


def fill_missing_with_median(df: pd.DataFrame,
                             cols: list) -> pd.DataFrame:
    """Fill NaN values in specified columns with their column median."""
    df = df.copy()
    for col in cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    return df


def add_era_label(df: pd.DataFrame,
                  cutoff_year: int = 2025) -> pd.DataFrame:
    """
    Add a binary 'era' column:
        'Past'    for dates before cutoff_year
        'Present' for dates in cutoff_year or later.

    This is the classification target used throughout the notebook.
    """
    df = df.copy()
    df["era"] = df["date"].dt.year.apply(
        lambda y: "Present" if y >= cutoff_year else "Past"
    )
    return df


def add_activity_level(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin daily step count into three ordinal categories:
        Low    < 5 000 steps
        Medium  5 000 – 9 999 steps
        High   >= 10 000 steps
    """
    df = df.copy()
    df["activity_level"] = pd.cut(
        df["steps"],
        bins=[-1, 4999, 9999, 999999],
        labels=["Low", "Medium", "High"],
    )
    return df


# ── 3. EXPLORATORY DATA ANALYSIS ────────────────────────────────────────────

def print_summary_stats(df: pd.DataFrame, cols: list) -> None:
    """Print descriptive statistics for a list of numeric columns."""
    print(df[cols].describe().round(2).to_string())


def plot_steps_over_time(df: pd.DataFrame) -> None:
    """
    Line chart of daily step count over the full data range,
    with a 30-day rolling average overlay.
    """
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(df["date"], df["steps"],
            color=PALETTE[0], alpha=0.25, linewidth=0.8, label="Daily")
    rolling = df["steps"].rolling(30, center=True).mean()
    ax.plot(df["date"], rolling,
            color=PALETTE[0], linewidth=2.2, label="30-day avg")
    ax.axhline(10000, color="#FF006E", linestyle="--",
               linewidth=1.2, alpha=0.7, label="10k goal")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=35)
    ax.set_title("Daily Step Count Over Time", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Steps")
    ax.legend()
    plt.tight_layout()
    plt.savefig("steps_over_time.png", bbox_inches="tight")
    plt.show()


def plot_era_comparison_boxplots(df: pd.DataFrame) -> None:
    """
    Side-by-side boxplots comparing Past vs Present for key metrics.
    """
    metrics = {
        "steps":           "Daily Steps",
        "active_calories": "Active Calories (Cal)",
        "distance_mi":     "Distance (mi)",
        "headphone_db":    "Headphone Volume (dBASPL)",
    }
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, (col, label) in zip(axes, metrics.items()):
        sns.boxplot(data=df, x="era", y=col, palette=PALETTE[:2],
                    order=["Past", "Present"], ax=ax, width=0.5)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Past (2023–2024) vs Present (2025–2026) Health Metrics",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("era_boxplots.png", bbox_inches="tight")
    plt.show()


def plot_weekday_heatmap(df: pd.DataFrame) -> None:
    """
    Heatmap of average daily steps by day-of-week and season.
    """
    pivot = (df.groupby(["season", "day_of_week"])["steps"]
               .mean()
               .reset_index()
               .pivot(index="season", columns="day_of_week", values="steps"))
    day_order    = ["Monday","Tuesday","Wednesday","Thursday","Friday",
                    "Saturday","Sunday"]
    season_order = ["Winter","Spring","Summer","Fall"]
    pivot = pivot.reindex(columns=day_order, index=season_order)

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="Blues",
                linewidths=0.5, ax=ax)
    ax.set_title("Avg Daily Steps by Season & Day of Week",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Season")
    plt.tight_layout()
    plt.savefig("heatmap_steps.png", bbox_inches="tight")
    plt.show()


def plot_monthly_trends(df: pd.DataFrame) -> None:
    """
    Bar chart showing average monthly steps, grouped by year.
    """
    df2 = df.copy()
    df2["year_month"] = df2["date"].dt.to_period("M")
    monthly = df2.groupby(["year", "month"])["steps"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(14, 4))
    for i, year in enumerate(sorted(monthly["year"].unique())):
        subset = monthly[monthly["year"] == year]
        ax.plot(subset["month"], subset["steps"],
                marker="o", label=str(year),
                color=PALETTE[i % len(PALETTE)], linewidth=2)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set_title("Average Monthly Steps by Year", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Steps")
    ax.legend(title="Year")
    plt.tight_layout()
    plt.savefig("monthly_trends.png", bbox_inches="tight")
    plt.show()


def plot_activity_level_distribution(df: pd.DataFrame) -> None:
    """
    Count plot of activity level (Low/Medium/High) split by era.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df, x="activity_level",
                  hue="era", palette=PALETTE[:2],
                  order=["Low", "Medium", "High"], ax=ax)
    ax.set_title("Activity Level Distribution: Past vs Present",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Activity Level")
    ax.set_ylabel("Number of Days")
    ax.legend(title="Era")
    plt.tight_layout()
    plt.savefig("activity_distribution.png", bbox_inches="tight")
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Pearson correlation heatmap for numeric health metrics."""
    num_cols = ["steps", "active_calories", "basal_calories",
                "distance_mi", "flights_climbed",
                "headphone_db", "walking_speed", "step_length_in"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", center=0, linewidths=0.5,
                vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Matrix of Health Metrics",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png", bbox_inches="tight")
    plt.show()


# ── 4. HYPOTHESIS TESTING ────────────────────────────────────────────────────

def two_sample_ttest(df: pd.DataFrame, col: str,
                     group_col: str = "era",
                     g1: str = "Past", g2: str = "Present",
                     alpha: float = 0.05) -> None:
    """
    Perform an independent-samples two-tailed t-test and print results.

    H0: The means of `col` are equal between g1 and g2.
    H1: The means are not equal.
    """
    a = df[df[group_col] == g1][col].dropna()
    b = df[df[group_col] == g2][col].dropna()
    t_stat, p_val = stats.ttest_ind(a, b)

    print(f"\n── t-test: {col} ({g1} vs {g2}) ──────────────────────")
    print(f"  H0: mean_{g1}({col}) = mean_{g2}({col})")
    print(f"  H1: mean_{g1}({col}) ≠ mean_{g2}({col})")
    print(f"  {g1:>8}  mean={a.mean():.2f}  n={len(a)}")
    print(f"  {g2:>8}  mean={b.mean():.2f}  n={len(b)}")
    print(f"  t = {t_stat:.4f},  p = {p_val:.6f},  α = {alpha}")
    if p_val < alpha:
        print(f"  → REJECT H0: significant difference (p < {alpha})")
    else:
        print(f"  → FAIL TO REJECT H0: no significant difference (p ≥ {alpha})")


def mannwhitney_test(df: pd.DataFrame, col: str,
                     group_col: str = "is_weekend",
                     g1: int = 0, g2: int = 1,
                     g1_label: str = "Weekday",
                     g2_label: str = "Weekend",
                     alpha: float = 0.05) -> None:
    """
    Mann-Whitney U test (non-parametric) between two groups.

    H0: The distributions of `col` are equal.
    H1: They differ.
    """
    a = df[df[group_col] == g1][col].dropna()
    b = df[df[group_col] == g2][col].dropna()
    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")

    print(f"\n── Mann-Whitney U: {col} ({g1_label} vs {g2_label}) ──")
    print(f"  H0: distribution of {col} is equal for {g1_label} and {g2_label}")
    print(f"  H1: distributions differ")
    print(f"  {g1_label:>8}  median={a.median():.2f}  n={len(a)}")
    print(f"  {g2_label:>8}  median={b.median():.2f}  n={len(b)}")
    print(f"  U = {u_stat:.1f},  p = {p_val:.6f},  α = {alpha}")
    if p_val < alpha:
        print(f"  → REJECT H0: significant difference (p < {alpha})")
    else:
        print(f"  → FAIL TO REJECT H0: no significant difference (p ≥ {alpha})")


# ── 5. CLASSIFICATION ────────────────────────────────────────────────────────

FEATURE_COLS = ["steps", "active_calories", "basal_calories",
                "distance_mi", "flights_climbed",
                "headphone_db", "walking_speed",
                "step_length_in", "walking_asymmetry",
                "is_weekend", "month", "day_num"]
TARGET_COL   = "era"


def prepare_classification_data(df: pd.DataFrame,
                                 feature_cols: list = FEATURE_COLS,
                                 target_col: str = TARGET_COL,
                                 test_size: float = 0.2,
                                 random_state: int = 42):
    """
    Encode target, drop rows with NaN in features, scale X,
    and split into train/test sets.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_cols, le
    """
    sub = df[feature_cols + [target_col]].dropna()
    le  = LabelEncoder()
    y   = le.fit_transform(sub[target_col])
    X   = sub[feature_cols].values

    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return train_test_split(X_scaled, y,
                            test_size=test_size,
                            random_state=random_state,
                            stratify=y), le, scaler, feature_cols


def tune_knn(X_train, y_train,
             k_range: range = range(1, 21)) -> int:
    """
    Cross-validate kNN for k in k_range and return the best k.
    Also plots accuracy vs k.
    """
    cv_scores = []
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(knn, X_train, y_train, cv=5)
        cv_scores.append(scores.mean())

    best_k = list(k_range)[int(np.argmax(cv_scores))]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(k_range), cv_scores, marker="o",
            color=PALETTE[0], linewidth=2)
    ax.axvline(best_k, color="#FF006E", linestyle="--",
               linewidth=1.5, label=f"Best k={best_k}")
    ax.set_title("kNN Cross-Validation Accuracy vs k",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("k (number of neighbors)")
    ax.set_ylabel("5-fold CV Accuracy")
    ax.legend()
    plt.tight_layout()
    plt.savefig("knn_tuning.png", bbox_inches="tight")
    plt.show()
    print(f"Best k = {best_k}  (CV accuracy = {max(cv_scores):.4f})")
    return best_k


def evaluate_classifier(model, X_test, y_test,
                         le: LabelEncoder,
                         model_name: str = "Classifier") -> None:
    """
    Print accuracy + classification report and display confusion matrix.
    """
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n── {model_name} ─────────────────────────────────────")
    print(f"  Accuracy : {acc:.4f} ({acc*100:.1f}%)")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=le.classes_))

    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix – {model_name}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"confusion_{model_name.replace(' ','_').lower()}.png",
                bbox_inches="tight")
    plt.show()


def plot_decision_tree(dt_model: DecisionTreeClassifier,
                       feature_cols: list,
                       class_names: list) -> None:
    """Visualize the fitted decision tree (max_depth=3 for readability)."""
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(dt_model, feature_names=feature_cols,
              class_names=class_names, filled=True,
              rounded=True, fontsize=9, ax=ax,
              max_depth=3)
    ax.set_title("Decision Tree (top 3 levels)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("decision_tree.png", bbox_inches="tight")
    plt.show()


def plot_feature_importance(dt_model: DecisionTreeClassifier,
                             feature_cols: list) -> None:
    """Bar chart of feature importances from a fitted Decision Tree."""
    importances = pd.Series(dt_model.feature_importances_,
                             index=feature_cols).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    importances.plot(kind="barh", color=PALETTE[2], ax=ax)
    ax.set_title("Decision Tree Feature Importances",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", bbox_inches="tight")
    plt.show()
