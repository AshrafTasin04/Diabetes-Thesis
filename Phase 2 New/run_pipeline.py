# ==============================================================================
# Final Model Pipeline: Diabetes Root Causes in Bangladesh
# Reproducible execution script adapted from thesis_final_model.ipynb
# ==============================================================================

import os, sys, glob, time, warnings, re, difflib, argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="Run Diabetes Thesis Pipeline")
parser.add_argument("--fast", action="store_true", help="Run quick test (FAST=True, ~2-4 mins)")
args = parser.parse_args()

FAST = args.fast

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Non-blocking backend for automated script execution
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

PROJECT_DIR = Path('.')
DATA_DIR = PROJECT_DIR / 'data'
FIG_DIR = PROJECT_DIR / 'figures_final'
RESULTS_DIR = PROJECT_DIR / 'results_final'
MODEL_DIR = PROJECT_DIR / 'models_final'

for folder in [FIG_DIR, RESULTS_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

def find_file(pattern):
    matches = sorted(glob.glob(str(DATA_DIR / pattern))) or sorted(glob.glob(str(PROJECT_DIR / pattern)))
    if not matches:
        raise FileNotFoundError(f"No file matching '{pattern}' found in {DATA_DIR} or {PROJECT_DIR}.")
    return matches[0]

RAW_REGIONAL = find_file('diabetes_dataset_11500*.csv')
RAW_UCI = find_file('diabetes_data_upload*.csv')

print(f"=== Starting Diabetes Thesis Pipeline ===")
print(f"Regional file : {RAW_REGIONAL}")
print(f"UCI file      : {RAW_UCI}")
print(f"FAST Mode     : {FAST}")

N_ITER = 4 if FAST else 12
N_REPEATS = 1 if FAST else 3

sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False})
CLASS_COLORS = {'Diabetic': '#2a78d6', 'Non-diabetic': '#eb6834'}
CLASS_ORDER = ['Diabetic', 'Non-diabetic']

FIGURES = {}
def save_fig(fig, name, caption):
    if name not in FIGURES:
        FIGURES[name] = (len(FIGURES) + 1, caption)
    number = FIGURES[name][0]
    FIGURES[name] = (number, caption)
    path = FIG_DIR / f'Fig{number:02d}_{name}.png'
    fig.savefig(path)
    plt.close(fig)
    print(f'  [Figure {number:02d}] {caption} -> saved to {path.name}')

def display_df(df, title=None, rows=5):
    if title:
        print(f"\n--- {title} ---")
    print(df.head(rows) if isinstance(df, pd.DataFrame) else df)

# ------------------------------------------------------------------------------
# Step 1: Load Data
# ------------------------------------------------------------------------------
print("\n[Step 1] Loading raw datasets...")
regional_raw = pd.read_csv(RAW_REGIONAL)
uci_raw = pd.read_csv(RAW_UCI)
print(f"Regional Raw Shape: {regional_raw.shape} | UCI Raw Shape: {uci_raw.shape}")

# ------------------------------------------------------------------------------
# Step 2: Preprocessing
# ------------------------------------------------------------------------------
print("\n[Step 2] Preprocessing...")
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
print(f"UCI: {uci_rows_raw} rows -> {len(uci)} after removing {uci_rows_raw - len(uci)} duplicates")

# 2b. Regional dataset
regional = regional_raw.drop(columns=['id']).copy()
valid_ranges = {'age': (1, 100), 'bmi': (10, 70), 'glucose_level': (40, 600), 'blood_pressure': (60, 250)}
bad = pd.Series(False, index=regional.index)
for col, (lo, hi) in valid_ranges.items():
    bad |= ~regional[col].between(lo, hi)
regional = regional[~bad]

district_fixes = {'Norail': 'Narail', 'Jaypurhat': 'Joypurhat', 'Cox Sadar': "Cox's Bazar", 'Cox Bazar': "Cox's Bazar",
                  'Sitakund': 'Chittagong', 'Subornachar': 'Noakhali'}
not_bangladesh = ['Madurai', 'Fatepur']
regional['district'] = regional['district'].str.strip().replace(district_fixes)
n = len(regional)
regional = regional[~regional['district'].isin(not_bangladesh)].reset_index(drop=True)
print(f"Regional: removed {n - len(regional)} non-Bangladesh rows")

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
print(f"Regional: {len(regional_raw)} raw -> {len(regional)} clean rows, {regional['district'].nunique()} districts, {regional['division'].nunique()} divisions")

# 2c. Feature lists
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
display_df(summary, "Table 1: Preprocessing Summary")

# ------------------------------------------------------------------------------
# Step 3: Exploratory Data Analysis
# ------------------------------------------------------------------------------
print("\n[Step 3] Exploratory Data Analysis...")
# Figure 1: Class balance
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

# Figure 2: Numeric feature distributions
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
save_fig(fig, 'numeric_distributions', 'Distribution of age, BMI, glucose and blood pressure in the regional dataset.')

# Figure 3: Symptoms by class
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
save_fig(fig, 'symptoms_by_class', 'Prevalence of each symptom and binary risk factor among diabetic and non-diabetic respondents.')

# Figures 4-5: Correlation heatmaps
for key, d in DATASETS.items():
    corr = d['df'][d['features'] + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap='vlag', vmin=-1, vmax=1, center=0, square=True, linewidths=0.5, annot=True, fmt='.2f',
                annot_kws={'size': 6.5}, cbar_kws={'shrink': 0.7}, ax=ax)
    fig.tight_layout()
    save_fig(fig, f'correlation_{key}', f"Pearson correlation matrix, {d['label']}.")

# Table 2 and Figure 6: Division & District prevalence
by_division = (regional.groupby('division')
               .agg(respondents=(TARGET, 'size'), prevalence_pct=(TARGET, lambda s: 100 * s.mean()),
                    mean_bmi=('bmi', 'mean'), mean_glucose=('glucose_level', 'mean'),
                    family_history_pct=('family_history', lambda s: 100 * s.mean()))
               .round(2).sort_values('prevalence_pct', ascending=False))
by_division.to_csv(RESULTS_DIR / 'Table02_prevalence_by_division.csv')
display_df(by_division, "Table 2: Prevalence by Division")

by_district = regional.groupby('district')[TARGET].mean().mul(100).sort_values()
fig, ax = plt.subplots(figsize=(8, 12))
ax.barh(by_district.index, by_district.values, color=CLASS_COLORS['Diabetic'], height=0.7)
ax.set_xlim(by_district.min() - 1, 100.2)
ax.set_xlabel('Diabetes prevalence (%)')
ax.tick_params(axis='y', labelsize=8)
ax.grid(axis='y', visible=False)
fig.tight_layout()
save_fig(fig, 'prevalence_by_district', 'Diabetes prevalence by district in the regional dataset.')

# Table 3: Univariate statistical tests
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
    display_df(d['tests'].head(6), f"Table 3: Univariate Tests ({d['label']})")

# ------------------------------------------------------------------------------
# Step 4: Train/Test Split
# ------------------------------------------------------------------------------
print("\n[Step 4] Stratified 80/20 train/test split...")
for key, d in DATASETS.items():
    X, y = d['df'][d['features']], d['df'][TARGET]
    d['X_train'], d['X_test'], d['y_train'], d['y_test'] = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"  {d['label']}: train {len(d['X_train'])} ({(d['y_train'] == 0).sum()} non-diabetic), "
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

# ------------------------------------------------------------------------------
# Step 5: Feature Selection
# ------------------------------------------------------------------------------
print("\n[Step 5] Feature selection with six ranking methods...")
def rank_features(X, y):
    scores = {}
    scores['Mutual information'] = mutual_info_classif(X, y, random_state=SEED)
    scores['Chi-square'] = chi2(X, y)[0]
    Xs = StandardScaler().fit_transform(X)
    rfecv = RFECV(LogisticRegression(class_weight='balanced', max_iter=2000), min_features_to_select=3,
                  cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring='balanced_accuracy').fit(Xs, y)
    scores['RFECV (LR)'] = -rfecv.ranking_.astype(float)
    scores['Random Forest'] = RandomForestClassifier(200, class_weight='balanced', random_state=SEED,
                                                     n_jobs=-1).fit(X, y).feature_importances_
    scores['L1 Logistic Reg.'] = np.abs(LogisticRegression(penalty='l1', C=0.1, solver='liblinear',
                                                           class_weight='balanced').fit(Xs, y).coef_[0])
    xgb = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=-1,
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
save_fig(fig, 'feature_selection_ranks', 'Feature ranks from six feature selection methods on the training data.')

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, d in zip(axes, DATASETS.values()):
    top = d['fs_ranks']['mean_rank'].head(10)[::-1]
    ax.barh(top.index, top.values, color='#2a78d6', height=0.6)
    ax.set_xlabel('Mean rank across six methods (lower = more important)')
    ax.set_title(d['label'])
fig.tight_layout()
save_fig(fig, 'feature_selection_top10', 'Top 10 features by mean rank across six feature selection methods.')

# ------------------------------------------------------------------------------
# Step 6: Model Tuning
# ------------------------------------------------------------------------------
print("\n[Step 6] Hyperparameter tuning with RandomizedSearchCV...")
def pipe(model):
    return Pipeline([('scaler', StandardScaler()), ('smote', SMOTE(k_neighbors=3, random_state=SEED)), ('model', model)])

SMOTE_OPTIONS = [SMOTE(k_neighbors=3, random_state=SEED), 'passthrough']

def model_space(y):
    spw = float((y == 0).sum() / (y == 1).sum())
    return {
        'Logistic Regression': (LogisticRegression(max_iter=3000),
            {'model__C': [0.01, 0.1, 1, 10], 'model__class_weight': [None, 'balanced']}),
        'Decision Tree': (DecisionTreeClassifier(random_state=SEED),
            {'model__max_depth': [3, 5, 8, None], 'model__min_samples_leaf': [1, 5, 10],
             'model__criterion': ['gini', 'entropy'], 'model__class_weight': [None, 'balanced']}),
        'Random Forest': (RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {'model__n_estimators': [150, 250], 'model__max_depth': [None, 6, 12],
             'model__min_samples_leaf': [1, 5], 'model__max_features': ['sqrt', 0.5],
             'model__class_weight': [None, 'balanced']}),
        'AdaBoost': (AdaBoostClassifier(random_state=SEED),
            {'model__n_estimators': [100, 200], 'model__learning_rate': [0.05, 0.1, 0.3]}),
        'Gradient Boosting': (GradientBoostingClassifier(random_state=SEED),
            {'model__n_estimators': [100, 200], 'model__learning_rate': [0.05, 0.1],
             'model__max_depth': [2, 3, 4], 'model__subsample': [0.8, 1.0]}),
        'XGBoost': (XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric='logloss'),
            {'model__n_estimators': [150, 300], 'model__max_depth': [2, 3, 5],
             'model__learning_rate': [0.05, 0.1], 'model__subsample': [0.8, 1.0],
             'model__colsample_bytree': [0.8, 1.0], 'model__scale_pos_weight': [1.0, spw]}),
        'LightGBM': (LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, subsample_freq=1),
            {'model__n_estimators': [150, 300], 'model__num_leaves': [15, 31], 'model__learning_rate': [0.05, 0.1],
             'model__subsample': [0.8, 1.0], 'model__class_weight': [None, 'balanced']}),
        'CatBoost': (CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=-1),
            {'model__iterations': [150, 300], 'model__depth': [3, 5], 'model__learning_rate': [0.05, 0.1],
             'model__l2_leaf_reg': [1, 3], 'model__auto_class_weights': ['None', 'Balanced']}),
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
        print(f"    {name:22s}: Balanced Acc = {search.best_score_:.4f} ({time.time() - t0:.1f}s)")
    return tuned, pd.DataFrame(rows).set_index('model')

for key, d in DATASETS.items():
    print(f"  Tuning models for {d['label']}...")
    d['tuned'], d['tuning'] = tune_all(d)
    d['tuning'].to_csv(RESULTS_DIR / f'Table05_tuning_{key}.csv')

# Build ensembles
TREE_MODELS = ['Decision Tree', 'Random Forest', 'AdaBoost', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost']
for key, d in DATASETS.items():
    top3 = d['tuning'].loc[TREE_MODELS, 'tuning_balanced_accuracy'].sort_values(ascending=False).index[:3].tolist()
    members = [(name, d['tuned'][name]) for name in top3]
    d['tuned']['Soft Voting'] = VotingClassifier(members, voting='soft', n_jobs=-1)
    d['tuned']['Stacking'] = StackingClassifier(
        members, final_estimator=LogisticRegression(class_weight='balanced', max_iter=2000),
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), stack_method='predict_proba', n_jobs=-1)
    d['tuned']['Baseline (majority)'] = DummyClassifier(strategy='most_frequent')
    print(f"  {d['label']}: Ensembles combine top 3 -> {top3}")

# ------------------------------------------------------------------------------
# Step 7: Compare All Models with Repeated CV
# ------------------------------------------------------------------------------
print("\n[Step 7] Evaluating all 11 models with Repeated Stratified CV...")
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
    print(f"  {d['label']} evaluated in {time.time() - t0:.1f}s. Winner by Balanced Acc: {d['best_name']}")
    display_df(table[['accuracy', 'balanced_accuracy', 'f1_macro', 'recall_non_diabetic', 'roc_auc']],
               f"Table 6: CV Comparison ({d['label']})")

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
save_fig(fig, 'model_comparison', 'Accuracy and balanced accuracy of all models under repeated CV.')

fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
for ax, d in zip(axes, DATASETS.values()):
    long = d['cv_folds'][MODEL_ORDER].melt(var_name='model', value_name='score')
    sns.boxplot(data=long, x='model', y='score', color='#86b6ef', width=0.55, fliersize=2, ax=ax)
    ax.set_xticks(range(len(MODEL_ORDER)), MODEL_ORDER, rotation=40, ha='right')
    ax.set_xlabel('')
    ax.set_title(d['label'])
axes[0].set_ylabel('Balanced accuracy per fold')
fig.tight_layout()
save_fig(fig, 'cv_fold_spread', 'Spread of balanced accuracy across cross-validation folds.')

# Wilcoxon signed-rank tests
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
    display_df(d['wilcoxon'].head(5), f"Table 7: Wilcoxon Significance Tests ({d['label']})")

# ------------------------------------------------------------------------------
# Step 8: Threshold Tuning
# ------------------------------------------------------------------------------
print("\n[Step 8] Decision threshold tuning on out-of-fold predictions...")
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)
for key, d in DATASETS.items():
    model = d['tuned'][d['best_name']]
    oof = cross_val_predict(model, d['X_train'], d['y_train'], cv=cv_tune, method='predict_proba', n_jobs=-1)[:, 1]
    curve = pd.DataFrame([{'threshold': t, **scores_at(d['y_train'], oof, t)} for t in THRESHOLDS])
    best_row = curve.loc[curve['balanced_accuracy'].idxmax()]
    default_row = curve.loc[(curve['threshold'] - 0.5).abs().idxmin()]
    d['threshold'] = float(best_row['threshold']) if best_row['balanced_accuracy'] > default_row['balanced_accuracy'] else 0.5
    d['threshold_curve'] = curve
    print(f"  {d['label']} ({d['best_name']}): OOF Balanced Acc {default_row['balanced_accuracy']:.3f} at 0.50 -> {best_row['balanced_accuracy']:.3f} at {best_row['threshold']:.2f}. Chosen: {d['threshold']:.2f}")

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
save_fig(fig, 'threshold_tuning', 'Effect of decision threshold on balanced accuracy and per-class recall.')

# ------------------------------------------------------------------------------
# Step 9: Final Test Evaluation
# ------------------------------------------------------------------------------
print("\n[Step 9] Evaluating final models on held-out 20% test set...")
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
    display_df(d['test_table'], f"Table 8: Test Results ({d['label']})", rows=12)

# Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, d in zip(axes, DATASETS.values()):
    pred = (d['test_proba'][d['best_name']] >= d['threshold']).astype(int)
    cm = confusion_matrix(d['y_test'], pred, labels=[1, 0])
    ConfusionMatrixDisplay(cm, display_labels=['Diabetic', 'Non-diabetic']).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f"{d['label']}: {d['best_name']}")
    ax.grid(False)
fig.tight_layout()
save_fig(fig, 'confusion_matrix_final', 'Confusion matrices of the final models on the held-out test set.')

# ROC and PR curves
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
    save_fig(fig, f'roc_pr_{key}', f"ROC and precision-recall curves on the test set, {d['label']}.")

# ------------------------------------------------------------------------------
# Step 10: Explainability (SHAP & Permutation)
# ------------------------------------------------------------------------------
print("\n[Step 10] Explainability analysis (SHAP & Permutation Importance)...")
SHAP_MODELS = ['Decision Tree', 'Random Forest', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost']

def shap_explain(pipeline, X):
    Xs = pd.DataFrame(pipeline.named_steps['scaler'].transform(X), columns=X.columns, index=X.index)
    ex = shap.TreeExplainer(pipeline.named_steps['model'])(Xs)
    if ex.values.ndim == 3:
        ex = ex[:, :, 1]
    ex.data = X.values
    return ex

for key, d in DATASETS.items():
    d['shap_name'] = d['cv_mean'].loc[SHAP_MODELS, 'balanced_accuracy'].idxmax()
    d['shap'] = shap_explain(d['fitted'][d['shap_name']], d['X_test'])
    print(f"  {d['label']}: TreeExplainer model = {d['shap_name']}")

    plt.figure()
    shap.plots.beeswarm(d['shap'], max_display=15, show=False)
    save_fig(plt.gcf(), f'shap_summary_{key}', f"SHAP summary plot for {d['shap_name']}, {d['label']} test set.")

    plt.figure()
    shap.plots.bar(d['shap'], max_display=15, show=False)
    save_fig(plt.gcf(), f'shap_importance_{key}', f"Mean absolute SHAP value per feature for {d['shap_name']}, {d['label']}.")

    y = d['y_test'].values
    for cls, word in [(1, 'diabetic'), (0, 'non-diabetic')]:
        plt.figure()
        shap.plots.waterfall(d['shap'][int(np.flatnonzero(y == cls)[0])], max_display=10, show=False)
        save_fig(plt.gcf(), f'shap_waterfall_{key}_{word}', f"SHAP explanation of one {word} person ({d['shap_name']}).")

# Permutation importance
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
save_fig(fig, 'permutation_importance', 'Permutation importance (ELI5 method) on the test set, top 10 features.')

# Table 9: Root Causes consensus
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
    display_df(d['root_causes'].head(7), f"Table 9: Identified Root Causes Consensus ({d['label']})")

# ------------------------------------------------------------------------------
# Step 11: Regional Division Analysis
# ------------------------------------------------------------------------------
print("\n[Step 11] Regional division analysis...")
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
display_df(top_factor, "Table 10: Top Risk Factor by Division")

fig, ax = plt.subplots(figsize=(12, 4.5))
sns.heatmap(div_share.iloc[:, :12], annot=True, fmt='.1f', cmap='Blues', linewidths=0.5,
            cbar_kws={'label': '% of total mean |SHAP|'}, ax=ax)
ax.set_ylabel('')
fig.tight_layout()
save_fig(fig, 'shap_by_division', f"Share of SHAP importance of top 12 features in each division ({d['shap_name']}).")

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
print(f"  {division_tests['significant'].sum()} of {len(division_tests)} features differ significantly between divisions (p < 0.05)")

# ------------------------------------------------------------------------------
# Step 12: Save Models & Final Summary
# ------------------------------------------------------------------------------
print("\n[Step 12] Serializing models and saving Table 12...")
for key, d in DATASETS.items():
    joblib.dump({'model': d['fitted'][d['best_name']], 'threshold': d['threshold'], 'features': d['features'],
                 'name': d['best_name']}, MODEL_DIR / f'final_model_{key}.joblib')

final = pd.DataFrame({d['label']: d['test_table'].loc[d['final_label']] for d in DATASETS.values()}).T
final.insert(0, 'final model', [f"{d['best_name']} (threshold {d['threshold']:.2f})" for d in DATASETS.values()])
final.to_csv(RESULTS_DIR / 'Table12_final_models.csv')
display_df(final, "Table 12: Final Models Summary")

figure_list = pd.DataFrame([{'figure': f'Figure {n}', 'file': f'Fig{n:02d}_{name}.png', 'caption': cap}
                            for name, (n, cap) in sorted(FIGURES.items(), key=lambda kv: kv[1][0])])
figure_list.to_csv(RESULTS_DIR / 'figure_list.csv', index=False)

print("\n=======================================================")
print(f"PIPELINE COMPLETED SUCCESSFULLY!")
print(f"Figures saved to : {FIG_DIR.resolve()}")
print(f"Tables saved to  : {RESULTS_DIR.resolve()}")
print(f"Models saved to  : {MODEL_DIR.resolve()}")
print("=======================================================")

