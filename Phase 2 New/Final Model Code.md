# Final model code for Google Colab

Diabetes root causes in Bangladesh: preprocessing, boosting models, ensembles, tuning and all report figures, in 29 cells. Copy each cell into its own Colab code cell and run them in order.

1. In Google Drive, create `My Drive/thesis_diabetes/data` and put `diabetes_dataset_11500.csv` and `diabetes_data_upload.csv` in it.
2. Open [colab.research.google.com](https://colab.research.google.com) and choose **File > New notebook**.
3. For each cell below, press **Copy**, click **+ Code** in Colab, paste, and press **Shift+Enter**. Wait for the green tick before the next cell.
4. Cell 2 asks for Google Drive access: allow it. Figures are saved in `My Drive/thesis_diabetes/figures_final`.

Cell 16 (model tuning) is the slow part, about 20-30 minutes in Colab. For a quick test, change `FAST = False` to `FAST = True` in Cell 3.

[Step 0](#step-0-setup)[Step 1](#step-1-load-the-data)[Step 2](#step-2-preprocessing)[Step 3](#step-3-exploratory-data-analysis)[Step 4](#step-4-train-test-split-and-cross-validation)[Step 5](#step-5-feature-selection)[Step 6](#step-6-models-boosting-and-tuning)[Step 7](#step-7-compare-all-models-with-repeated-cross-validation)[Step 8](#step-8-decision-threshold-tuning)[Step 9](#step-9-final-evaluation-on-the-test-set)[Step 10](#step-10-explainability-shap-and-eli5)[Step 11](#step-11-regional-analysis-regional-dataset)[Step 12](#step-12-save-the-final-models-results-and-figure-list)

## Step 0: Setup

Cell 1Install XGBoost, LightGBM, CatBoost, SHAP, ELI5 and the other extra libraries

```
# Install the libraries Colab does not include (takes about 1 minute)
import sys
if 'google.colab' in sys.modules:
    !pip install -q imbalanced-learn xgboost lightgbm catboost shap eli5 geopandas
```

Cell 2Connect Google Drive and find the two CSV files in My Drive/thesis_diabetes/data

```
# Connect Google Drive and find the data files
import os, glob
from pathlib import Path

if 'google.colab' in sys.modules:
    from google.colab import drive
    drive.mount('/content/drive')
    PROJECT_DIR = Path('/content/drive/MyDrive/thesis_diabetes')
else:
    PROJECT_DIR = Path('.')            # running on your own computer: use the current folder

DATA_DIR = PROJECT_DIR / 'data'
FIG_DIR = PROJECT_DIR / 'figures_final'
RESULTS_DIR = PROJECT_DIR / 'results_final'
MODEL_DIR = PROJECT_DIR / 'models_final'
for folder in [FIG_DIR, RESULTS_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

def find_file(pattern):
    matches = sorted(glob.glob(str(DATA_DIR / pattern)))
    if not matches:
        raise FileNotFoundError(
            f"No file matching '{pattern}' in {DATA_DIR}. Upload it to Google Drive at "
            f"My Drive/thesis_diabetes/data/ and run this cell again.")
    return matches[0]

RAW_REGIONAL = find_file('diabetes_dataset_11500*.csv')
RAW_UCI = find_file('diabetes_data_upload*.csv')
print('Regional file:', RAW_REGIONAL)
print('UCI file     :', RAW_UCI)
```

Cell 3Imports, settings (FAST switch) and the save_fig helper that numbers every figure

```
# Imports and settings
import time, warnings, re, difflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy.stats import chi2_contingency, mannwhitneyu, kruskal, wilcoxon

from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     RandomizedSearchCV, ParameterGrid, cross_validate, cross_val_predict)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif, chi2, RFECV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier,
                              VotingClassifier, StackingClassifier)
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score, make_scorer, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve, precision_recall_curve)
from sklearn.inspection import permutation_importance
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import shap

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

# FAST = True gives a quick test run (about 10 minutes in Colab). Use FAST = False for the numbers in the thesis.
FAST = False
N_ITER = 4 if FAST else 12          # random settings tried per model during tuning
N_REPEATS = 1 if FAST else 3        # repeats of 5-fold cross-validation for the final comparison

sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False})
CLASS_COLORS = {'Diabetic': '#2a78d6', 'Non-diabetic': '#eb6834'}
CLASS_ORDER = ['Diabetic', 'Non-diabetic']

# Every report figure goes through save_fig: it gets a number, a caption and a 300 dpi PNG.
FIGURES = {}
def save_fig(fig, name, caption):
    if name not in FIGURES:
        FIGURES[name] = (len(FIGURES) + 1, caption)
    number = FIGURES[name][0]
    FIGURES[name] = (number, caption)
    path = FIG_DIR / f'Fig{number:02d}_{name}.png'
    fig.savefig(path)
    plt.show()
    print(f'Figure {number}. {caption}\n  saved: {path.name}')

print('Ready. FAST =', FAST)
```

## Step 1: Load the data

Cell 4Load both datasets and show the first rows and class counts

```
regional_raw = pd.read_csv(RAW_REGIONAL)
uci_raw = pd.read_csv(RAW_UCI)
print('Regional:', regional_raw.shape, '| UCI:', uci_raw.shape)
display(regional_raw.head(3))
display(uci_raw.head(3))
print(regional_raw['diabetes'].value_counts().rename({1: 'diabetic', 0: 'non-diabetic'}))
print(uci_raw['class'].value_counts())
```

## Step 2: Preprocessing

Cell 5Clean UCI: encode Yes/No as 1/0 and remove duplicate rows

```
# 2a. UCI Sylhet
uci = uci_raw.copy()
uci.columns = uci.columns.str.strip().str.lower().str.replace(' ', '_')
uci = uci.rename(columns={'class': 'diabetes'})
binary_cols = [c for c in uci.columns if c not in ('age', 'gender', 'diabetes')]
uci[binary_cols] = uci[binary_cols].replace({'Yes': 1, 'No': 0}).astype(int)
uci['gender'] = uci['gender'].map({'Male': 1, 'Female': 0})
uci['diabetes'] = uci['diabetes'].map({'Positive': 1, 'Negative': 0})
assert uci.isna().sum().sum() == 0
uci_rows_raw = len(uci)
uci = uci.drop_duplicates().reset_index(drop=True)
print(f'UCI: {uci_rows_raw} rows -> {len(uci)} after removing {uci_rows_raw - len(uci)} duplicates')
```

Cell 6Clean the regional data: impossible values, district names, divisions

```
# 2b. Regional dataset
regional = regional_raw.drop(columns=['id']).copy()
print('Missing values:', regional.isna().sum().sum(), '| duplicate rows:', regional.duplicated().sum())

valid_ranges = {'age': (1, 100), 'bmi': (10, 70), 'glucose_level': (40, 600), 'blood_pressure': (60, 250)}
bad = pd.Series(False, index=regional.index)
for col, (lo, hi) in valid_ranges.items():
    bad |= ~regional[col].between(lo, hi)
regional = regional[~bad]
print('Rows with impossible values removed:', bad.sum())

district_fixes = {'Norail': 'Narail', 'Jaypurhat': 'Joypurhat', 'Cox Sadar': "Cox's Bazar", 'Cox Bazar': "Cox's Bazar",
                  'Sitakund': 'Chittagong', 'Subornachar': 'Noakhali'}
not_bangladesh = ['Madurai', 'Fatepur']
regional['district'] = regional['district'].str.strip().replace(district_fixes)
n = len(regional)
regional = regional[~regional['district'].isin(not_bangladesh)].reset_index(drop=True)
print('Rows from districts outside Bangladesh removed:', n - len(regional))

divisions = {
    'Barisal':    ['Barguna', 'Barisal', 'Bhola', 'Jhalokati', 'Patuakhali', 'Pirojpur'],
    'Chittagong': ['Bandarban', 'Brahmanbaria', 'Chandpur', 'Chittagong', 'Comilla', "Cox's Bazar", 'Feni',
                   'Khagrachhari', 'Lakshmipur', 'Noakhali', 'Rangamati'],
    'Dhaka':      ['Dhaka', 'Faridpur', 'Gazipur', 'Gopalganj', 'Kishoreganj', 'Madaripur', 'Manikganj',
                   'Munshiganj', 'Narayanganj', 'Narsingdi', 'Rajbari', 'Shariatpur', 'Tangail'],
    'Khulna':     ['Bagerhat', 'Chuadanga', 'Jashore', 'Jhenaidah', 'Khulna', 'Kushtia', 'Magura', 'Meherpur',
                   'Narail', 'Satkhira'],
    'Mymensingh': ['Jamalpur', 'Mymensingh', 'Netrokona', 'Sherpur'],
    'Rajshahi':   ['Bogra', 'Chapainawabganj', 'Joypurhat', 'Naogaon', 'Natore', 'Pabna', 'Rajshahi', 'Sirajganj'],
    'Rangpur':    ['Dinajpur', 'Gaibandha', 'Kurigram', 'Lalmonirhat', 'Nilphamari', 'Panchagarh', 'Rangpur',
                   'Thakurgaon'],
    'Sylhet':     ['Habiganj', 'Moulvibazar', 'Sunamganj', 'Sylhet'],
}
district_to_division = {d: div for div, ds in divisions.items() for d in ds}
regional['division'] = regional['district'].map(district_to_division)
assert regional['division'].notna().all(), 'a district has no division'
print(f"Regional: {len(regional_raw)} rows -> {len(regional)} rows, {regional['district'].nunique()} districts, "
      f"{regional['division'].nunique()} divisions")
```

Cell 7Feature lists, save the clean data, Table 1 (preprocessing summary)

```
# 2c. Feature lists and the preprocessing summary table
TARGET = 'diabetes'
SYMPTOMS = ['age', 'gender', 'polyuria', 'polydipsia', 'sudden_weight_loss', 'weakness', 'polyphagia',
            'genital_thrush', 'visual_blurring', 'itching', 'irritability', 'delayed_healing', 'partial_paresis',
            'muscle_stiffness', 'alopecia', 'obesity']
CLINICAL = ['blood_pressure', 'bmi', 'glucose_level', 'family_history']

DATASETS = {
    'regional': {'label': 'Regional dataset', 'df': regional, 'features': SYMPTOMS + CLINICAL},
    'uci':      {'label': 'UCI Sylhet dataset', 'df': uci, 'features': SYMPTOMS},
}
for d in DATASETS.values():
    d['df']['class'] = d['df'][TARGET].map({1: 'Diabetic', 0: 'Non-diabetic'})

summary = pd.DataFrame([
    {'dataset': 'Regional', 'raw rows': len(regional_raw), 'clean rows': len(regional),
     'features': len(SYMPTOMS + CLINICAL), 'diabetic': int(regional[TARGET].sum()),
     'non-diabetic': int((regional[TARGET] == 0).sum())},
    {'dataset': 'UCI Sylhet', 'raw rows': len(uci_raw), 'clean rows': len(uci), 'features': len(SYMPTOMS),
     'diabetic': int(uci[TARGET].sum()), 'non-diabetic': int((uci[TARGET] == 0).sum())},
])
summary['non-diabetic %'] = (100 * summary['non-diabetic'] / summary['clean rows']).round(2)
summary.to_csv(RESULTS_DIR / 'Table01_preprocessing_summary.csv', index=False)
regional.to_csv(DATA_DIR / 'clean_regional.csv', index=False)
uci.to_csv(DATA_DIR / 'clean_uci.csv', index=False)
display(summary)
```

## Step 3: Exploratory data analysis

Cell 8Figure 1: class balance

```
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, d in zip(axes, DATASETS.values()):
    counts = d['df']['class'].value_counts().reindex(CLASS_ORDER)
    bars = ax.bar(counts.index, counts.values, width=0.55, color=[CLASS_COLORS[c] for c in counts.index])
    for bar, v in zip(bars, counts.values):
        ax.annotate(f'{v:,}\n({100 * v / counts.sum():.1f}%)', (bar.get_x() + bar.get_width() / 2, v),
                    ha='center', va='bottom', xytext=(0, 3), textcoords='offset points', fontsize=10)
    ax.set_title(d['label'])
    ax.set_ylabel('Respondents')
    ax.set_ylim(0, counts.max() * 1.25)
fig.tight_layout()
save_fig(fig, 'class_balance', 'Class distribution of the regional and UCI Sylhet datasets after preprocessing.')
```

Cell 9Figure 2: numeric feature distributions and box plots

```
NUMERIC = ['age', 'bmi', 'glucose_level', 'blood_pressure']
fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
for i, col in enumerate(NUMERIC):
    sns.histplot(regional[col], bins=30, ax=axes[0, i], color=CLASS_COLORS['Diabetic'], edgecolor='white')
    axes[0, i].set_title(col)
    axes[0, i].set_xlabel('')
    sns.boxplot(data=regional, x='class', y=col, order=CLASS_ORDER, hue='class', palette=CLASS_COLORS,
                ax=axes[1, i], width=0.5, legend=False)
    axes[1, i].set_xlabel('')
fig.tight_layout()
save_fig(fig, 'numeric_distributions', 'Distribution of age, BMI, glucose and blood pressure in the regional dataset '
         '(top) and their comparison between diabetic and non-diabetic respondents (bottom).')
```

Cell 10Figure 3: symptoms by class

```
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
for ax, d in zip(axes, DATASETS.values()):
    cols = [c for c in d['features'] if c not in NUMERIC]
    rates = d['df'].groupby('class')[cols].mean().T * 100
    rates = rates.assign(gap=rates['Diabetic'] - rates['Non-diabetic']).sort_values('gap')
    y = np.arange(len(rates))
    for offset, cls in [(0.19, 'Diabetic'), (-0.19, 'Non-diabetic')]:
        ax.barh(y + offset, rates[cls], height=0.34, color=CLASS_COLORS[cls], label=cls)
    ax.set_yticks(y, rates.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel('% of respondents with the symptom')
    ax.set_title(d['label'])
axes[0].legend(frameon=False, loc='lower right')
fig.tight_layout()
save_fig(fig, 'symptoms_by_class', 'Prevalence of each symptom and binary risk factor among diabetic and non-diabetic '
         'respondents, sorted by the difference between the classes.')
```

Cell 11Figures 4-5: correlation heatmaps

```
for key, d in DATASETS.items():
    corr = d['df'][d['features'] + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap='vlag', vmin=-1, vmax=1, center=0, square=True, linewidths=0.5, annot=True, fmt='.2f',
                annot_kws={'size': 6.5}, cbar_kws={'shrink': 0.7}, ax=ax)
    fig.tight_layout()
    save_fig(fig, f'correlation_{key}', f"Pearson correlation matrix of the features and the target, {d['label']}.")
```

Cell 12Table 2 and Figure 6: prevalence by division and district

```
by_division = (regional.groupby('division')
               .agg(respondents=(TARGET, 'size'), prevalence_pct=(TARGET, lambda s: 100 * s.mean()),
                    mean_bmi=('bmi', 'mean'), mean_glucose=('glucose_level', 'mean'),
                    family_history_pct=('family_history', lambda s: 100 * s.mean()))
               .round(2).sort_values('prevalence_pct', ascending=False))
by_division.to_csv(RESULTS_DIR / 'Table02_prevalence_by_division.csv')
display(by_division)

by_district = regional.groupby('district')[TARGET].mean().mul(100).sort_values()
fig, ax = plt.subplots(figsize=(8, 12))
ax.barh(by_district.index, by_district.values, color=CLASS_COLORS['Diabetic'], height=0.7)
ax.set_xlim(by_district.min() - 1, 100.2)
ax.set_xlabel('Diabetes prevalence (%), axis starts near the minimum')
ax.tick_params(axis='y', labelsize=8)
ax.grid(axis='y', visible=False)
fig.tight_layout()
save_fig(fig, 'prevalence_by_district', 'Diabetes prevalence by district in the regional dataset.')
```

Cell 13Table 3: chi-square and Mann-Whitney tests

```
# Univariate statistical tests (Table 3)
def univariate_tests(df, features):
    rows = []
    for col in features:
        if col in NUMERIC:
            pos, neg = df.loc[df[TARGET] == 1, col], df.loc[df[TARGET] == 0, col]
            u, p = mannwhitneyu(pos, neg)
            rows.append({'feature': col, 'test': 'Mann-Whitney U', 'p_value': p,
                         'effect_size': abs(1 - 2 * u / (len(pos) * len(neg)))})
        else:
            table = pd.crosstab(df[col], df[TARGET])
            stat, p, _, _ = chi2_contingency(table)
            rows.append({'feature': col, 'test': 'Chi-square', 'p_value': p,
                         'effect_size': np.sqrt(stat / (table.values.sum() * (min(table.shape) - 1)))})
    out = pd.DataFrame(rows).sort_values('p_value')
    out['significant'] = out['p_value'] < 0.05
    return out.round(4)

for key, d in DATASETS.items():
    d['tests'] = univariate_tests(d['df'], d['features'])
    d['tests'].to_csv(RESULTS_DIR / f'Table03_univariate_tests_{key}.csv', index=False)
    print(d['label'])
    display(d['tests'].head(10))
```

## Step 4: Train/test split and cross-validation

Cell 14Stratified 80/20 split, cross-validation plan and metrics (accuracy and balanced accuracy)

```
for key, d in DATASETS.items():
    X, y = d['df'][d['features']], d['df'][TARGET]
    d['X_train'], d['X_test'], d['y_train'], d['y_test'] = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"{d['label']}: train {len(d['X_train'])} ({(d['y_train'] == 0).sum()} non-diabetic), "
          f"test {len(d['X_test'])} ({(d['y_test'] == 0).sum()} non-diabetic)")

cv_tune = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_eval = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=SEED)

def pr_auc_minority(estimator, X, y):
    return average_precision_score(y == 0, estimator.predict_proba(X)[:, 0])

SCORING = {
    'accuracy': 'accuracy',
    'balanced_accuracy': 'balanced_accuracy',
    'f1_macro': 'f1_macro',
    'recall_diabetic': make_scorer(recall_score, pos_label=1),
    'recall_non_diabetic': make_scorer(recall_score, pos_label=0, zero_division=0),
    'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
    'roc_auc': 'roc_auc',
    'pr_auc_non_diabetic': pr_auc_minority,
}

def scores_at(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {'accuracy': accuracy_score(y_true, pred), 'balanced_accuracy': balanced_accuracy_score(y_true, pred),
            'f1_macro': f1_score(y_true, pred, average='macro'),
            'recall_diabetic': recall_score(y_true, pred, pos_label=1),
            'recall_non_diabetic': recall_score(y_true, pred, pos_label=0, zero_division=0),
            'precision_macro': precision_score(y_true, pred, average='macro', zero_division=0),
            'roc_auc': roc_auc_score(y_true, proba), 'pr_auc_non_diabetic': average_precision_score(y_true == 0, 1 - proba)}
```

## Step 5: Feature selection

Cell 15Feature selection with six methods: Table 4, Figures 7-8

```
def rank_features(X, y):
    scores = {}
    scores['Mutual information'] = mutual_info_classif(X, y, random_state=SEED)
    scores['Chi-square'] = chi2(X, y)[0]
    Xs = StandardScaler().fit_transform(X)
    rfecv = RFECV(LogisticRegression(class_weight='balanced', max_iter=2000), min_features_to_select=3,
                  cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring='balanced_accuracy').fit(Xs, y)
    scores['RFECV (LR)'] = -rfecv.ranking_.astype(float)
    scores['Random Forest'] = RandomForestClassifier(300, class_weight='balanced', random_state=SEED,
                                                     n_jobs=-1).fit(X, y).feature_importances_
    scores['L1 Logistic Reg.'] = np.abs(LogisticRegression(penalty='l1', C=0.1, solver='liblinear',
                                                           class_weight='balanced').fit(Xs, y).coef_[0])
    xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=-1,
                        scale_pos_weight=(y == 0).sum() / (y == 1).sum(), eval_metric='logloss').fit(X, y)
    gain = xgb.get_booster().get_score(importance_type='gain')
    scores['XGBoost gain'] = np.array([gain.get(f, 0.0) for f in X.columns])
    ranks = pd.DataFrame(scores, index=X.columns).rank(ascending=False, method='min').astype(int)
    ranks['mean_rank'] = ranks.mean(axis=1).round(2)
    return ranks.sort_values('mean_rank')

for key, d in DATASETS.items():
    d['fs_ranks'] = rank_features(d['X_train'], d['y_train'])
    d['fs_ranks'].to_csv(RESULTS_DIR / f'Table04_feature_ranks_{key}.csv')

fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
for ax, d in zip(axes, DATASETS.values()):
    sns.heatmap(d['fs_ranks'].drop(columns='mean_rank'), annot=True, fmt='d', cmap='Blues_r', cbar=False,
                linewidths=0.5, ax=ax)
    ax.set_title(d['label'])
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
fig.tight_layout()
save_fig(fig, 'feature_selection_ranks', 'Feature ranks from six feature selection methods on the training data '
         '(1 = most important). Rows are sorted by mean rank.')

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, d in zip(axes, DATASETS.values()):
    top = d['fs_ranks']['mean_rank'].head(10)[::-1]
    ax.barh(top.index, top.values, color='#2a78d6', height=0.6)
    ax.set_xlabel('Mean rank across six methods (lower = more important)')
    ax.set_title(d['label'])
fig.tight_layout()
save_fig(fig, 'feature_selection_top10', 'Top 10 features by mean rank across the six feature selection methods.')
```

## Step 6: Models, boosting and tuning

Cell 16Define and tune 8 models with RandomizedSearchCV, including 5 boosting models (Table 5)

```
def pipe(model):
    return Pipeline([('scaler', StandardScaler()), ('smote', SMOTE(k_neighbors=3, random_state=SEED)), ('model', model)])

SMOTE_OPTIONS = [SMOTE(k_neighbors=3, random_state=SEED), 'passthrough']

# Each model uses 1 CPU thread; the search runs several models in parallel instead (much faster in Colab).
def model_space(y):
    spw = float((y == 0).sum() / (y == 1).sum())       # weight for XGBoost when not using SMOTE
    return {
        'Logistic Regression': (LogisticRegression(max_iter=3000),
            {'model__C': [0.01, 0.03, 0.1, 0.3, 1, 3, 10], 'model__class_weight': [None, 'balanced']}),
        'Decision Tree': (DecisionTreeClassifier(random_state=SEED),
            {'model__max_depth': [3, 4, 5, 8, 12, None], 'model__min_samples_leaf': [1, 5, 10, 20],
             'model__criterion': ['gini', 'entropy'], 'model__class_weight': [None, 'balanced']}),
        'Random Forest': (RandomForestClassifier(random_state=SEED, n_jobs=1),
            {'model__n_estimators': [200, 300], 'model__max_depth': [None, 6, 10, 16],
             'model__min_samples_leaf': [1, 3, 5, 10], 'model__max_features': ['sqrt', 0.5],
             'model__class_weight': [None, 'balanced', 'balanced_subsample']}),
        'AdaBoost': (AdaBoostClassifier(random_state=SEED),
            {'model__n_estimators': [100, 200, 400], 'model__learning_rate': [0.03, 0.1, 0.3, 1.0]}),
        'Gradient Boosting': (GradientBoostingClassifier(random_state=SEED),
            {'model__n_estimators': [100, 200, 300], 'model__learning_rate': [0.03, 0.05, 0.1],
             'model__max_depth': [2, 3, 4], 'model__subsample': [0.8, 1.0]}),
        'XGBoost': (XGBClassifier(random_state=SEED, n_jobs=1, eval_metric='logloss'),
            {'model__n_estimators': [200, 400], 'model__max_depth': [2, 3, 4, 6],
             'model__learning_rate': [0.03, 0.05, 0.1], 'model__subsample': [0.8, 1.0],
             'model__colsample_bytree': [0.8, 1.0], 'model__min_child_weight': [1, 3, 5],
             'model__scale_pos_weight': [1.0, spw]}),
        'LightGBM': (LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, subsample_freq=1),
            {'model__n_estimators': [200, 400], 'model__num_leaves': [7, 15, 31], 'model__learning_rate': [0.03, 0.05, 0.1],
             'model__subsample': [0.8, 1.0], 'model__colsample_bytree': [0.8, 1.0],
             'model__min_child_samples': [5, 10, 20], 'model__class_weight': [None, 'balanced']}),
        'CatBoost': (CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=1),
            {'model__iterations': [200, 400], 'model__depth': [3, 4, 6], 'model__learning_rate': [0.03, 0.05, 0.1],
             'model__l2_leaf_reg': [1, 3, 5], 'model__auto_class_weights': ['None', 'Balanced', 'SqrtBalanced']}),
    }

def tune_all(d):
    tuned, rows = {}, []
    for name, (model, grid) in model_space(d['y_train']).items():
        t0 = time.time()
        grid = {**grid, 'smote': SMOTE_OPTIONS}
        n_iter = min(N_ITER, len(ParameterGrid(grid)))
        search = RandomizedSearchCV(pipe(model), grid, n_iter=n_iter, cv=cv_tune, scoring='balanced_accuracy',
                                    random_state=SEED, n_jobs=-1, error_score='raise')
        search.fit(d['X_train'], d['y_train'])
        tuned[name] = search.best_estimator_
        best = {k.replace('model__', ''): v for k, v in search.best_params_.items()}
        best['smote'] = 'SMOTE' if best['smote'] != 'passthrough' else 'none'
        rows.append({'model': name, 'tuning_balanced_accuracy': round(search.best_score_, 4),
                     'seconds': round(time.time() - t0), 'best_settings': best})
        print(f"  {name:20s} {search.best_score_:.4f}  ({time.time() - t0:.0f}s)")
    return tuned, pd.DataFrame(rows).set_index('model')

for key, d in DATASETS.items():
    print(d['label'])
    d['tuned'], d['tuning'] = tune_all(d)
    d['tuning'].to_csv(RESULTS_DIR / f'Table05_tuning_{key}.csv')
```

Cell 17Build the soft voting and stacking ensembles and the baseline

```
# Ensembles built from the three best tuned tree/boosting models
TREE_MODELS = ['Decision Tree', 'Random Forest', 'AdaBoost', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost']

for key, d in DATASETS.items():
    top3 = d['tuning'].loc[TREE_MODELS, 'tuning_balanced_accuracy'].sort_values(ascending=False).index[:3].tolist()
    members = [(name, d['tuned'][name]) for name in top3]
    d['tuned']['Soft Voting'] = VotingClassifier(members, voting='soft', n_jobs=1)
    d['tuned']['Stacking'] = StackingClassifier(
        members, final_estimator=LogisticRegression(class_weight='balanced', max_iter=2000),
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), stack_method='predict_proba', n_jobs=1)
    d['tuned']['Baseline (majority)'] = DummyClassifier(strategy='most_frequent')
    print(f"{d['label']}: ensembles combine {top3}")
```

## Step 7: Compare all models with repeated cross-validation

Cell 18Compare all 11 models with repeated cross-validation (Table 6)

```
MODEL_ORDER = ['Baseline (majority)', 'Logistic Regression', 'Decision Tree', 'Random Forest', 'AdaBoost',
               'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost', 'Soft Voting', 'Stacking']

for key, d in DATASETS.items():
    t0 = time.time()
    means, sds, folds = {}, {}, {}
    for name in MODEL_ORDER:
        res = cross_validate(d['tuned'][name], d['X_train'], d['y_train'], cv=cv_eval, scoring=SCORING, n_jobs=-1)
        means[name] = {m: res[f'test_{m}'].mean() for m in SCORING}
        sds[name] = {m: res[f'test_{m}'].std() for m in SCORING}
        folds[name] = res['test_balanced_accuracy']
    d['cv_mean'], d['cv_sd'] = pd.DataFrame(means).T, pd.DataFrame(sds).T
    d['cv_folds'] = pd.DataFrame(folds)
    table = d['cv_mean'].round(3).astype(str) + ' ± ' + d['cv_sd'].round(3).astype(str)
    table.to_csv(RESULTS_DIR / f'Table06_cv_comparison_{key}.csv')
    d['best_name'] = d['cv_mean'].drop(index='Baseline (majority)')['balanced_accuracy'].idxmax()
    print(f"{d['label']} ({time.time() - t0:.0f}s). Best by balanced accuracy: {d['best_name']}")
    display(table[['accuracy', 'balanced_accuracy', 'f1_macro', 'recall_non_diabetic', 'roc_auc']])
```

Cell 19Figures 9-10: model comparison and fold spread

```
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
for ax, d in zip(axes, DATASETS.values()):
    m, s = d['cv_mean'].loc[MODEL_ORDER], d['cv_sd'].loc[MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))
    ax.bar(x - 0.2, m['accuracy'], 0.38, yerr=s['accuracy'], color='#86b6ef', label='Accuracy', capsize=2)
    ax.bar(x + 0.2, m['balanced_accuracy'], 0.38, yerr=s['balanced_accuracy'], color='#2a78d6',
           label='Balanced accuracy', capsize=2)
    ax.axhline(0.5, color='grey', ls='--', lw=1)
    ax.set_xticks(x, MODEL_ORDER, rotation=40, ha='right')
    ax.set_ylim(0, 1.05)
    ax.set_title(d['label'])
axes[0].set_ylabel('Cross-validated score (mean ± SD)')
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout()
save_fig(fig, 'model_comparison', 'Accuracy and balanced accuracy of all models under repeated 5-fold cross-'
         'validation. The dashed line marks chance level (0.5) for balanced accuracy.')

fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
for ax, d in zip(axes, DATASETS.values()):
    long = d['cv_folds'][MODEL_ORDER].melt(var_name='model', value_name='score')
    sns.boxplot(data=long, x='model', y='score', color='#86b6ef', width=0.55, fliersize=2, ax=ax)
    ax.set_xticks(range(len(MODEL_ORDER)), MODEL_ORDER, rotation=40, ha='right')
    ax.set_xlabel('')
    ax.set_title(d['label'])
axes[0].set_ylabel('Balanced accuracy per fold')
fig.tight_layout()
save_fig(fig, 'cv_fold_spread', 'Spread of balanced accuracy across cross-validation folds for each model.')
```

Cell 20Table 7: Wilcoxon tests, best model vs each other model

```
# Wilcoxon signed-rank test: is the best model significantly better than each other model? (Table 7)
for key, d in DATASETS.items():
    best, rows = d['best_name'], []
    for name in MODEL_ORDER:
        if name == best:
            continue
        diff = d['cv_folds'][best] - d['cv_folds'][name]
        p = wilcoxon(d['cv_folds'][best], d['cv_folds'][name]).pvalue if diff.abs().sum() > 0 else 1.0
        rows.append({'comparison': f'{best} vs {name}', 'mean_difference': round(diff.mean(), 4),
                     'p_value': round(p, 4), 'significant': p < 0.05})
    d['wilcoxon'] = pd.DataFrame(rows)
    d['wilcoxon'].to_csv(RESULTS_DIR / f'Table07_wilcoxon_{key}.csv', index=False)
    print(d['label'])
    display(d['wilcoxon'])
```

## Step 8: Decision threshold tuning

Cell 21Threshold tuning for the best model: Figure 11

```
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)

for key, d in DATASETS.items():
    model = d['tuned'][d['best_name']]
    oof = cross_val_predict(model, d['X_train'], d['y_train'], cv=cv_tune, method='predict_proba', n_jobs=-1)[:, 1]
    curve = pd.DataFrame([{'threshold': t, **scores_at(d['y_train'], oof, t)} for t in THRESHOLDS])
    best_row = curve.loc[curve['balanced_accuracy'].idxmax()]
    default_row = curve.loc[(curve['threshold'] - 0.5).abs().idxmin()]
    d['threshold'] = float(best_row['threshold']) if best_row['balanced_accuracy'] > default_row['balanced_accuracy'] else 0.5
    d['threshold_curve'] = curve
    print(f"{d['label']} ({d['best_name']}): out-of-fold balanced accuracy {default_row['balanced_accuracy']:.3f} at 0.50 "
          f"-> {best_row['balanced_accuracy']:.3f} at {best_row['threshold']:.2f}. Chosen threshold: {d['threshold']:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, d in zip(axes, DATASETS.values()):
    c = d['threshold_curve']
    for col, color, label in [('balanced_accuracy', '#2a78d6', 'Balanced accuracy'),
                              ('recall_diabetic', '#1baf7a', 'Recall (diabetic)'),
                              ('recall_non_diabetic', '#eb6834', 'Recall (non-diabetic)')]:
        ax.plot(c['threshold'], c[col], color=color, lw=2, label=label)
    ax.axvline(d['threshold'], color='grey', ls='--', lw=1)
    ax.text(d['threshold'], 0.03, f" chosen {d['threshold']:.2f}", color='grey', fontsize=9)
    ax.set_xlabel('Decision threshold for "diabetic"')
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{d['label']} ({d['best_name']})")
axes[0].set_ylabel('Out-of-fold score')
axes[0].legend(frameon=False, loc='center left')
fig.tight_layout()
save_fig(fig, 'threshold_tuning', 'Effect of the decision threshold on balanced accuracy and per-class recall '
         '(out-of-fold predictions on the training set). The dashed line marks the chosen threshold.')
```

## Step 9: Final evaluation on the test set

Cell 22Score every model on the test set (Table 8)

```
for key, d in DATASETS.items():
    d['fitted'], d['test_proba'], rows = {}, {}, {}
    for name in MODEL_ORDER:
        m = d['tuned'][name].fit(d['X_train'], d['y_train'])
        d['fitted'][name] = m
        d['test_proba'][name] = m.predict_proba(d['X_test'])[:, 1]
        rows[name] = scores_at(d['y_test'], d['test_proba'][name], 0.5)
    final_label = f"FINAL: {d['best_name']} (threshold {d['threshold']:.2f})"
    rows[final_label] = scores_at(d['y_test'], d['test_proba'][d['best_name']], d['threshold'])
    d['test_table'] = pd.DataFrame(rows).T.round(3)
    d['test_table'].to_csv(RESULTS_DIR / f'Table08_test_results_{key}.csv')
    d['final_label'] = final_label
    print(f"{d['label']}: test set has {len(d['y_test'])} rows, {(d['y_test'] == 0).sum()} non-diabetic")
    display(d['test_table'])
```

Cell 23Figures 12-14: confusion matrix, ROC and precision-recall curves

```
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, d in zip(axes, DATASETS.values()):
    pred = (d['test_proba'][d['best_name']] >= d['threshold']).astype(int)
    cm = confusion_matrix(d['y_test'], pred, labels=[1, 0])
    ConfusionMatrixDisplay(cm, display_labels=['Diabetic', 'Non-diabetic']).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f"{d['label']}: {d['best_name']}")
    ax.grid(False)
fig.tight_layout()
save_fig(fig, 'confusion_matrix_final', 'Confusion matrices of the final models on the held-out test set.')

PALETTE = ['#9a9a9a', '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#7a4fd6', '#c2410c',
           '#0e7490', '#111111']
for key, d in DATASETS.items():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for color, name in zip(PALETTE, MODEL_ORDER):
        p = d['test_proba'][name]
        lw = 3 if name == d['best_name'] else 1.4
        fpr, tpr, _ = roc_curve(d['y_test'], p)
        axes[0].plot(fpr, tpr, color=color, lw=lw, label=f"{name} ({roc_auc_score(d['y_test'], p):.3f})")
        prec, rec, _ = precision_recall_curve(d['y_test'] == 0, 1 - p)
        axes[1].step(rec, prec, where='post', color=color, lw=lw,
                     label=f"{name} ({average_precision_score(d['y_test'] == 0, 1 - p):.3f})")
    axes[0].plot([0, 1], [0, 1], color='grey', ls='--', lw=1)
    axes[0].set(xlabel='False positive rate', ylabel='True positive rate', title='ROC curves (AUC)')
    axes[1].set(xlabel='Recall', ylabel='Precision', title='Precision-recall, non-diabetic class (AP)', ylim=(0, 1.05))
    for ax in axes:
        ax.legend(fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    save_fig(fig, f'roc_pr_{key}', f"ROC and precision-recall curves of all models on the test set, {d['label']}. "
             'The final model is drawn with a thicker line.')
```

## Step 10: Explainability (SHAP and ELI5)

Cell 24SHAP plots for the best tree model: Figures 15-22

```
SHAP_MODELS = ['Decision Tree', 'Random Forest', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost']

def shap_explain(pipeline, X):
    Xs = pd.DataFrame(pipeline.named_steps['scaler'].transform(X), columns=X.columns, index=X.index)
    ex = shap.TreeExplainer(pipeline.named_steps['model'])(Xs)
    if ex.values.ndim == 3:
        ex = ex[:, :, 1]
    ex.data = X.values          # show original values on the plots
    return ex

for key, d in DATASETS.items():
    d['shap_name'] = d['cv_mean'].loc[SHAP_MODELS, 'balanced_accuracy'].idxmax()
    d['shap'] = shap_explain(d['fitted'][d['shap_name']], d['X_test'])
    print(f"{d['label']}: SHAP model = {d['shap_name']}")

    plt.figure()
    shap.plots.beeswarm(d['shap'], max_display=15, show=False)
    save_fig(plt.gcf(), f'shap_summary_{key}', f"SHAP summary plot for {d['shap_name']}, {d['label']} test set. "
             'Each dot is one person; red means a high feature value.')
    plt.figure()
    shap.plots.bar(d['shap'], max_display=15, show=False)
    save_fig(plt.gcf(), f'shap_importance_{key}', f"Mean absolute SHAP value per feature for {d['shap_name']}, "
             f"{d['label']}.")
    y = d['y_test'].values
    for cls, word in [(1, 'diabetic'), (0, 'non-diabetic')]:
        plt.figure()
        shap.plots.waterfall(d['shap'][int(np.flatnonzero(y == cls)[0])], max_display=10, show=False)
        save_fig(plt.gcf(), f'shap_waterfall_{key}_{word}', f"SHAP explanation of one {word} person in the "
                 f"{d['label']} test set ({d['shap_name']}).")
```

Cell 25Permutation importance (ELI5): Figure 23

```
# Permutation importance of the final model on the test set (ELI5 method)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (key, d) in zip(axes, DATASETS.items()):
    r = permutation_importance(d['fitted'][d['best_name']], d['X_test'], d['y_test'], scoring='balanced_accuracy',
                               n_repeats=10, random_state=SEED, n_jobs=-1)
    d['perm'] = pd.Series(r.importances_mean, index=d['X_test'].columns).sort_values(ascending=False)
    top = d['perm'].head(10)[::-1]
    std = pd.Series(r.importances_std, index=d['X_test'].columns)[top.index]
    ax.barh(top.index, top.values, xerr=std.values, color='#2a78d6', height=0.6, capsize=2)
    ax.set_xlabel('Drop in balanced accuracy when shuffled')
    ax.set_title(f"{d['label']} ({d['best_name']})")
fig.tight_layout()
save_fig(fig, 'permutation_importance', 'Permutation importance (ELI5 method) of the final models on the test set, '
         'top 10 features.')

try:   # the same result shown with ELI5 itself, if it is installed
    import eli5
    from eli5.sklearn import PermutationImportance
    d = DATASETS['uci']
    perm = PermutationImportance(d['fitted'][d['best_name']], scoring='balanced_accuracy', n_iter=10,
                                 random_state=SEED).fit(d['X_test'], d['y_test'])
    display(eli5.show_weights(perm, feature_names=list(d['X_test'].columns), top=10))
except Exception as e:
    print('ELI5 display skipped:', e)
```

Cell 26Table 9: root-cause table

```
# Root-cause table: features that rank high in feature selection, SHAP and permutation importance (Table 9)
for key, d in DATASETS.items():
    shap_imp = pd.Series(np.abs(d['shap'].values).mean(0), index=d['X_test'].columns)
    table = pd.DataFrame({
        'feature_selection_rank': d['fs_ranks']['mean_rank'].rank(method='min'),
        'shap_rank': shap_imp.rank(ascending=False, method='min'),
        'permutation_rank': d['perm'].rank(ascending=False, method='min'),
    }).astype(int)
    table['votes_top5'] = (table <= 5).sum(axis=1)
    table['mean_rank'] = table.drop(columns='votes_top5').mean(axis=1).round(2)
    d['root_causes'] = table.sort_values(['votes_top5', 'mean_rank'], ascending=[False, True])
    d['root_causes'].to_csv(RESULTS_DIR / f'Table09_root_causes_{key}.csv')
    print(d['label'])
    display(d['root_causes'].head(8))
```

## Step 11: Regional analysis (regional dataset)

Cell 27Regional analysis: SHAP by division (Figure 24), Tables 10-11

```
d = DATASETS['regional']
X_all = d['df'][d['features']]
ex_all = shap_explain(d['fitted'][d['shap_name']], X_all)
shap_df = pd.DataFrame(np.abs(ex_all.values).astype(float), columns=d['features'], index=X_all.index)
shap_df['division'] = d['df']['division']
div_share = shap_df.groupby('division')[d['features']].mean()
div_share = div_share.div(div_share.sum(axis=1), axis=0) * 100
div_share = div_share[div_share.mean().sort_values(ascending=False).index]
top_factor = pd.DataFrame({'top_factor': div_share.idxmax(axis=1), 'share_pct': div_share.max(axis=1).round(1),
                           'second_factor': div_share.apply(lambda r: r.sort_values().index[-2], axis=1)})
top_factor.to_csv(RESULTS_DIR / 'Table10_top_factor_by_division.csv')
display(top_factor)

fig, ax = plt.subplots(figsize=(12, 4.5))
sns.heatmap(div_share.iloc[:, :12], annot=True, fmt='.1f', cmap='Blues', linewidths=0.5,
            cbar_kws={'label': '% of total mean |SHAP|'}, ax=ax)
ax.set_ylabel('')
fig.tight_layout()
save_fig(fig, 'shap_by_division', f"Share of SHAP importance of the top 12 features in each division "
         f"({d['shap_name']}, regional dataset).")

rows = []
for col in d['features']:
    if col in NUMERIC:
        stat, p = kruskal(*[g[col].values for _, g in d['df'].groupby('division')])
        test = 'Kruskal-Wallis'
    else:
        stat, p, _, _ = chi2_contingency(pd.crosstab(d['df']['division'], d['df'][col]))
        test = 'Chi-square'
    rows.append({'feature': col, 'test': test, 'statistic': round(stat, 3), 'p_value': round(p, 4), 'significant': p < 0.05})
division_tests = pd.DataFrame(rows).sort_values('p_value')
division_tests.to_csv(RESULTS_DIR / 'Table11_division_tests.csv', index=False)
print(f"{division_tests['significant'].sum()} of {len(division_tests)} features differ between divisions (p < 0.05)")
display(division_tests.head(8))
```

Cell 28Figure 25: district maps (needs internet)

```
# District maps (needs internet; downloads open boundaries from geoBoundaries)
import geopandas as gpd
GEO_URL = ('https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/main/releaseData/'
           'gbOpen/BGD/ADM2/geoBoundaries-BGD-ADM2_simplified.geojson')
ALIASES = {'jessore': 'jashore', 'bogura': 'bogra', 'brahamanbaria': 'brahmanbaria', 'maulvibazar': 'moulvibazar',
           'netrakona': 'netrokona', 'nawabganj': 'chapainawabganj', 'barishal': 'barisal', 'chattogram': 'chittagong',
           'cumilla': 'comilla', 'jhalakati': 'jhalokati', 'khagrachari': 'khagrachhari', 'laksmipur': 'lakshmipur'}
norm = lambda s: ALIASES.get(re.sub(r'[^a-z]', '', str(s).lower()), re.sub(r'[^a-z]', '', str(s).lower()))

try:
    geo = gpd.read_file(GEO_URL)
    stats = (d['df'].groupby('district').agg(prevalence_pct=(TARGET, lambda s: 100 * s.mean()))
             .join(shap_df.assign(district=d['df']['district']).groupby('district')[d['features']].mean()
                   .idxmax(axis=1).rename('top_factor')))
    keys = {norm(k): k for k in stats.index}
    geo['key'] = geo['shapeName'].map(norm)
    for k in set(keys) - set(geo['key']):
        match = difflib.get_close_matches(k, geo['key'], n=1, cutoff=0.75)
        if match:
            geo.loc[geo['key'] == match[0], 'key'] = k
    geo = geo.merge(stats, left_on=geo['key'].map(keys), right_index=True, how='left')
    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    geo.plot(column='prevalence_pct', cmap='Blues', legend=True, ax=axes[0], edgecolor='white', linewidth=0.4,
             missing_kwds={'color': '#e0e0e0'}, legend_kwds={'label': 'Prevalence (%)', 'shrink': 0.6})
    geo.plot(column='top_factor', categorical=True, legend=True, ax=axes[1], edgecolor='white', linewidth=0.4,
             cmap='tab10', missing_kwds={'color': '#e0e0e0'}, legend_kwds={'loc': 'lower left', 'frameon': False})
    axes[0].set_title('Diabetes prevalence')
    axes[1].set_title('Top SHAP factor')
    for ax in axes:
        ax.set_axis_off()
    fig.tight_layout()
    save_fig(fig, 'district_maps', 'Diabetes prevalence (left) and the most important SHAP factor (right) by district, '
             'regional dataset. Grey districts have no data.')
except Exception as e:
    print('Map skipped (no internet or download blocked):', e)
```

## Step 12: Save the final models, results and figure list

Cell 29Save the final models, Table 12 and the list of figure captions

```
for key, d in DATASETS.items():
    joblib.dump({'model': d['fitted'][d['best_name']], 'threshold': d['threshold'], 'features': d['features'],
                 'name': d['best_name']}, MODEL_DIR / f'final_model_{key}.joblib')

final = pd.DataFrame({d['label']: d['test_table'].loc[d['final_label']] for d in DATASETS.values()}).T
final.insert(0, 'final model', [f"{d['best_name']} (threshold {d['threshold']:.2f})" for d in DATASETS.values()])
final.to_csv(RESULTS_DIR / 'Table12_final_models.csv')
display(final)

figure_list = pd.DataFrame([{'figure': f'Figure {n}', 'file': f'Fig{n:02d}_{name}.png', 'caption': cap}
                            for name, (n, cap) in sorted(FIGURES.items(), key=lambda kv: kv[1][0])])
figure_list.to_csv(RESULTS_DIR / 'figure_list.csv', index=False)
for _, r in figure_list.iterrows():
    print(f"{r['figure']}. {r['caption']}")
print('\nFigures:', FIG_DIR, '\nTables :', RESULTS_DIR, '\nModels :', MODEL_DIR)
```