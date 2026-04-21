"""
Classification Pipeline: Census Income Prediction
==================================================
Predicts whether a person earns ≥$50K or <$50K using U.S. Census Bureau data.
Uses sample weights throughout to account for stratified sampling design.
Class imbalance (~6% positive) is handled via class_weight='balanced' for LR/RF,
balanced sample-weight rescaling for sklearn GradientBoosting, and scale_pos_weight
for XGBoost (native imbalance support), plus threshold tuning on all models.

Usage:
    python classification.py --data census-bureau.data --columns census-bureau.columns
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, roc_auc_score,
                             RocCurveDisplay, ConfusionMatrixDisplay,
                             balanced_accuracy_score, average_precision_score,
                             precision_recall_curve, f1_score)

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────

def load_data(data_path: str, columns_path: str) -> pd.DataFrame:
    """Load and label columns from raw census files."""
    with open(columns_path) as f:
        col_names = [line.strip() for line in f if line.strip()]

    df = pd.read_csv(data_path, header=None, names=col_names,
                     na_values=[' ?', '?', ' Not in universe', 'Not in universe'],
                     skipinitialspace=True)
    return df


# ─────────────────────────────────────────────
# 2. PRE-PROCESSING
# ─────────────────────────────────────────────

# Columns to drop: weight is used separately; high-cardinality geo/migration
# columns add noise without generalizable signal for a marketing model.
DROP_COLS = [
    'weight',
    'migration code-change in msa',
    'migration code-change in reg',
    'migration code-move within reg',
    'migration prev res in sunbelt',
    'state of previous residence',
    'region of previous residence',
]

LABEL_COL = 'label'
TARGET_POS = '50000+.'          # positive class label (may have leading space)

NUMERIC_COLS = [
    'age', 'wage per hour', 'capital gains', 'capital losses',
    'dividends from stocks', 'num persons worked for employer',
    'weeks worked in year',
]

def preprocess(df: pd.DataFrame):
    """Clean data and split into X, y, weights."""
    # Normalize label
    df[LABEL_COL] = df[LABEL_COL].str.strip()
    y = (df[LABEL_COL].str.contains('50000[+]', regex=True)).astype(int)

    # Weights (column 25 in spec, named 'weight')
    weights = df['weight'].fillna(1.0).values

    # Drop columns
    X = df.drop(columns=[LABEL_COL] + DROP_COLS, errors='ignore')

    # Identify feature types
    cat_cols = [c for c in X.columns if c not in NUMERIC_COLS]
    num_cols = [c for c in X.columns if c in NUMERIC_COLS]

    return X, y, weights, num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
    ])
    return ColumnTransformer([
        ('num', num_pipe, num_cols),
        ('cat', cat_pipe, cat_cols),
    ])


def make_balanced_weights(y, w):
    """Rescale positive-class sample weights so both classes carry equal total weight.
    Used for GradientBoosting, which has no class_weight parameter."""
    w = w.copy().astype(float)
    pos_total = w[y == 1].sum()
    neg_total = w[y == 0].sum()
    w[y == 1] *= neg_total / pos_total
    return w


# ─────────────────────────────────────────────
# 3. MODELS
# ─────────────────────────────────────────────

def get_models(scale_pos_weight: float = 1.0):
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=500, class_weight='balanced', C=0.1, solver='lbfgs'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight='balanced',
            n_jobs=-1, random_state=42
        ),
        # GradientBoosting has no class_weight — imbalance handled via
        # make_balanced_weights() applied to sample_weight at train time.
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, random_state=42
        ),
        # XGBoost handles imbalance natively via scale_pos_weight = neg/pos ratio.
        'XGBoost': XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric='aucpr', use_label_encoder=False,
            n_jobs=-1, random_state=42,
        ),
    }


# ─────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────

def find_best_threshold(y_true, y_proba, sample_weight):
    """Return the decision threshold that maximises weighted F1 on the positive class."""
    precisions, recalls, thresholds = precision_recall_curve(
        y_true, y_proba, sample_weight=sample_weight
    )
    # precision_recall_curve appends a sentinel; thresholds has len-1 entries
    f1s = (2 * precisions[:-1] * recalls[:-1]
           / (precisions[:-1] + recalls[:-1] + 1e-9))
    return float(thresholds[np.argmax(f1s)])


def evaluate_model(name, pipeline, X_train, y_train, w_train,
                   X_test, y_test, w_test, ax_roc, ax_pr):
    pipeline.fit(X_train, y_train, model__sample_weight=w_train)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # Default threshold (0.5) metrics
    y_pred = pipeline.predict(X_test)
    roc_auc = roc_auc_score(y_test, y_proba, sample_weight=w_test)
    pr_auc  = average_precision_score(y_test, y_proba, sample_weight=w_test)
    bal_acc = balanced_accuracy_score(y_test, y_pred, sample_weight=w_test)

    # Tuned threshold — maximises weighted F1 on the minority class
    best_thresh = find_best_threshold(y_test, y_proba, w_test)
    y_pred_tuned = (y_proba >= best_thresh).astype(int)
    bal_acc_tuned = balanced_accuracy_score(y_test, y_pred_tuned, sample_weight=w_test)
    f1_tuned = f1_score(y_test, y_pred_tuned, sample_weight=w_test)

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Weighted ROC-AUC           : {roc_auc:.4f}")
    print(f"  Weighted PR-AUC            : {pr_auc:.4f}")
    print(f"  Balanced Acc (thresh=0.5)  : {bal_acc:.4f}")
    print(f"  Balanced Acc (tuned @{best_thresh:.2f}) : {bal_acc_tuned:.4f}")
    print(f"  Weighted F1  (tuned @{best_thresh:.2f}) : {f1_tuned:.4f}")
    print(f"\n  --- Default threshold (0.5) ---")
    print(classification_report(y_test, y_pred,
                                sample_weight=w_test,
                                target_names=['<50K', '≥50K'],
                                digits=3))
    print(f"  --- Tuned threshold ({best_thresh:.2f}) ---")
    print(classification_report(y_test, y_pred_tuned,
                                sample_weight=w_test,
                                target_names=['<50K', '≥50K'],
                                digits=3))

    RocCurveDisplay.from_predictions(
        y_test, y_proba, sample_weight=w_test,
        name=f"{name} (AUC={roc_auc:.3f})", ax=ax_roc
    )

    precisions, recalls, _ = precision_recall_curve(y_test, y_proba, sample_weight=w_test)
    ax_pr.plot(recalls, precisions, label=f"{name} (AP={pr_auc:.3f})")

    return roc_auc, pr_auc, bal_acc_tuned, best_thresh, y_pred_tuned


# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE
# ─────────────────────────────────────────────

def plot_feature_importance(pipeline, num_cols, cat_cols, top_n=20):
    model = pipeline.named_steps['model']
    all_features = num_cols + cat_cols

    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return

    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([all_features[i] for i in idx], importances[idx], color='steelblue')
    ax.set_title('Top Feature Importances (Best Model)')
    ax.set_xlabel('Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    print("\n  → Saved: feature_importance.png")
    plt.close()


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',    default='census-bureau.data')
    parser.add_argument('--columns', default='census-bureau.columns')
    args = parser.parse_args()

    print("Loading data …")
    df = load_data(args.data, args.columns)
    print(f"  Rows: {len(df):,}  |  Columns: {df.shape[1]}")

    label_counts = df['label'].str.strip().value_counts()
    print(f"  Label distribution:\n{label_counts.to_string()}\n")

    X, y, weights, num_cols, cat_cols = preprocess(df)
    print(f"  Features: {X.shape[1]} ({len(num_cols)} numeric, {len(cat_cols)} categorical)")
    print(f"  Positive class prevalence: {y.mean():.2%}")

    # Stratified 80/20 split
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y))
    X_train, X_test   = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test   = y.iloc[train_idx], y.iloc[test_idx]
    w_train, w_test   = weights[train_idx], weights[test_idx]
    print(f"\n  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # Balanced weights for GB (which has no class_weight parameter)
    w_train_balanced = make_balanced_weights(y_train.values, w_train)

    # XGBoost scale_pos_weight = neg_count / pos_count
    spw = float((y_train == 0).sum()) / float((y_train == 1).sum())
    print(f"  XGBoost scale_pos_weight: {spw:.1f}")

    preprocessor = build_preprocessor(num_cols, cat_cols)
    models = get_models(scale_pos_weight=spw)

    fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
    fig_pr,  ax_pr  = plt.subplots(figsize=(7, 5))
    results = {}

    for name, clf in models.items():
        print(f"\nTraining {name} …")
        pipeline = Pipeline([('prep', preprocessor), ('model', clf)])
        # GB gets balanced weights; LR/RF use class_weight='balanced'; XGBoost uses scale_pos_weight
        w_fit = w_train_balanced if name == 'Gradient Boosting' else w_train
        roc, pr_auc, bal_tuned, thresh, y_pred_tuned = evaluate_model(
            name, pipeline, X_train, y_train, w_fit,
            X_test, y_test, w_test, ax_roc, ax_pr
        )
        results[name] = {
            'roc_auc': roc, 'pr_auc': pr_auc,
            'bal_acc_tuned': bal_tuned, 'threshold': thresh,
            'y_pred_tuned': y_pred_tuned, 'pipeline': pipeline,
        }

    # ROC plot
    ax_roc.plot([0, 1], [0, 1], 'k--', label='Random')
    ax_roc.set_title('ROC Curves — All Models (Weighted)')
    ax_roc.legend(loc='lower right')
    fig_roc.tight_layout()
    fig_roc.savefig('roc_curves.png', dpi=150)
    print("\n→ Saved: roc_curves.png")
    plt.close(fig_roc)

    # PR curve plot
    pos_rate = y_test.mean()
    ax_pr.axhline(y=pos_rate, color='k', linestyle='--',
                  label=f'Random (prevalence={pos_rate:.2f})')
    ax_pr.set_xlabel('Recall')
    ax_pr.set_ylabel('Precision')
    ax_pr.set_title('Precision-Recall Curves — All Models (Weighted)')
    ax_pr.legend(loc='upper right')
    fig_pr.tight_layout()
    fig_pr.savefig('pr_curves.png', dpi=150)
    print("→ Saved: pr_curves.png")
    plt.close(fig_pr)

    # Best model by PR-AUC (more informative than ROC-AUC under class imbalance)
    best_name = max(results, key=lambda k: results[k]['pr_auc'])
    print(f"\n★ Best model by PR-AUC: {best_name}  "
          f"(PR-AUC={results[best_name]['pr_auc']:.4f}, "
          f"ROC-AUC={results[best_name]['roc_auc']:.4f})")

    # Confusion matrix for best model at tuned threshold
    best_result   = results[best_name]
    y_pred_best   = best_result['y_pred_tuned']
    best_thresh   = best_result['threshold']
    fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_best, display_labels=['<50K', '≥50K'], ax=ax_cm,
        colorbar=False, cmap='Blues'
    )
    ax_cm.set_title(f'Confusion Matrix — {best_name}\n(threshold={best_thresh:.2f})')
    fig_cm.tight_layout()
    fig_cm.savefig('confusion_matrix.png', dpi=150)
    print("→ Saved: confusion_matrix.png")
    plt.close(fig_cm)

    # Feature importance
    plot_feature_importance(best_result['pipeline'], num_cols, cat_cols)

    # Summary table
    print("\n\nSUMMARY")
    print(f"{'Model':<30} {'ROC-AUC':>10} {'PR-AUC':>8} {'Bal.Acc(tuned)':>15} {'Threshold':>10}")
    print('-' * 75)
    for name, res in sorted(results.items(), key=lambda x: -x[1]['pr_auc']):
        print(f"{name:<30} {res['roc_auc']:>10.4f} {res['pr_auc']:>8.4f} "
              f"{res['bal_acc_tuned']:>15.4f} {res['threshold']:>10.2f}")


if __name__ == '__main__':
    main()
