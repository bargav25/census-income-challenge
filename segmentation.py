"""
Segmentation Model: Census Population Clustering
=================================================
Creates customer segments using K-Means clustering on preprocessed census
features. Profiles each cluster for marketing actionability.

Usage:
    python segmentation.py --data census-bureau.data --columns census-bureau.columns
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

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

NUMERIC_COLS = [
    'age', 'wage per hour', 'capital gains', 'capital losses',
    'dividends from stocks', 'num persons worked for employer',
    'weeks worked in year',
]

# Key profiling columns (human-readable and high signal)
PROFILE_COLS = {
    'numeric': ['age', 'wage per hour', 'capital gains',
                'dividends from stocks', 'weeks worked in year'],
    'categorical': ['education', 'marital stat', 'sex', 'race',
                    'class of worker', 'major occupation code'],
}

# ─────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ─────────────────────────────────────────────

def load_data(data_path, columns_path):
    with open(columns_path) as f:
        col_names = [line.strip() for line in f if line.strip()]
    df = pd.read_csv(data_path, header=None, names=col_names,
                     na_values=[' ?', '?', ' Not in universe', 'Not in universe'],
                     skipinitialspace=True)
    return df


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


# ─────────────────────────────────────────────
# 2. ELBOW + SILHOUETTE — CHOOSE K
# ─────────────────────────────────────────────

def find_optimal_k(X_transformed, sample_size=20_000, k_range=range(3, 9)):
    """Evaluate K using inertia (elbow) and silhouette on a sample."""
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X_transformed), size=min(sample_size, len(X_transformed)),
                     replace=False)
    X_sample = X_transformed[idx]

    inertias, silhouettes = [], []
    for k in k_range:
        km = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=5)
        labels = km.fit_predict(X_sample)
        inertias.append(km.inertia_)
        sil = silhouette_score(X_sample, labels, sample_size=5000, random_state=42)
        silhouettes.append(sil)
        print(f"  k={k}: inertia={km.inertia_:,.0f}  silhouette={sil:.4f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(list(k_range), inertias, 'bo-')
    axes[0].set_xlabel('Number of clusters (k)')
    axes[0].set_ylabel('Inertia')
    axes[0].set_title('Elbow Curve')

    axes[1].plot(list(k_range), silhouettes, 'rs-')
    axes[1].set_xlabel('Number of clusters (k)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Scores')

    plt.tight_layout()
    plt.savefig('cluster_selection.png', dpi=150)
    print("  → Saved: cluster_selection.png")
    plt.close()

    best_k = list(k_range)[np.argmax(silhouettes)]
    return best_k


# ─────────────────────────────────────────────
# 3. FIT KMEANS
# ─────────────────────────────────────────────

def fit_kmeans(X_transformed, k):
    print(f"\nFitting K-Means with k={k} on full dataset …")
    km = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    labels = km.fit_predict(X_transformed)
    print(f"  Cluster sizes: {np.bincount(labels)}")
    return km, labels


# ─────────────────────────────────────────────
# 4. PCA VISUALIZATION
# ─────────────────────────────────────────────

def plot_pca(X_transformed, labels, sample_size=15_000):
    print("\nGenerating PCA plot …")
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X_transformed), size=min(sample_size, len(X_transformed)),
                     replace=False)
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_transformed[idx])
    lab_sample = labels[idx]

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(np.unique(labels))))
    for k, color in zip(np.unique(labels), colors):
        mask = lab_sample == k
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=[color], s=5,
                   alpha=0.4, label=f'Cluster {k}')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
    ax.set_title('Cluster Visualization (PCA Projection)')
    ax.legend(markerscale=3)
    plt.tight_layout()
    plt.savefig('cluster_pca.png', dpi=150)
    print("  → Saved: cluster_pca.png")
    plt.close()


# ─────────────────────────────────────────────
# 5. PROFILE CLUSTERS
# ─────────────────────────────────────────────

def profile_clusters(df_orig, labels, weights):
    """Build a human-readable profile table for each cluster."""
    df_profile = df_orig.copy()
    df_profile['_cluster'] = labels
    df_profile['_weight']  = weights
    df_profile['_label_bin'] = (df_profile[LABEL_COL].str.strip()
                                 .str.contains('50000[+]', regex=True)).astype(int)

    rows = []
    for k in sorted(df_profile['_cluster'].unique()):
        sub = df_profile[df_profile['_cluster'] == k]
        w   = sub['_weight']
        row = {'cluster': k, 'n': len(sub), 'pct_pop': len(sub) / len(df_profile)}

        # Weighted numeric means
        for col in PROFILE_COLS['numeric']:
            if col in sub.columns:
                vals = pd.to_numeric(sub[col], errors='coerce')
                row[f'avg_{col}'] = np.average(vals.fillna(vals.median()), weights=w)

        # Income split
        row['pct_high_income'] = np.average(sub['_label_bin'], weights=w)

        # Top category per column
        for col in PROFILE_COLS['categorical']:
            if col in sub.columns:
                mode = (sub.groupby(col)['_weight'].sum()
                        .idxmax() if col in sub.columns else 'N/A')
                row[f'top_{col}'] = mode

        rows.append(row)

    return pd.DataFrame(rows).set_index('cluster')


def plot_cluster_profiles(profile_df):
    """Heat-map of standardized numeric cluster profiles."""
    num_cols_profile = [c for c in profile_df.columns if c.startswith('avg_')]
    if not num_cols_profile:
        return

    heat = profile_df[num_cols_profile].T
    heat.index = [c.replace('avg_', '').title() for c in heat.index]

    # Standardize each row for comparability
    heat_norm = heat.apply(lambda r: (r - r.mean()) / (r.std() + 1e-9), axis=1)

    fig, ax = plt.subplots(figsize=(max(6, len(profile_df) * 1.5), 5))
    sns.heatmap(heat_norm, annot=heat.round(1), fmt='g', cmap='RdYlGn',
                linewidths=0.5, ax=ax, cbar_kws={'label': 'Std. deviation from mean'})
    ax.set_xlabel('Cluster')
    ax.set_title('Cluster Numeric Profile (raw values annotated)')
    plt.tight_layout()
    plt.savefig('cluster_heatmap.png', dpi=150)
    print("  → Saved: cluster_heatmap.png")
    plt.close()


def plot_income_distribution(profile_df):
    """Bar chart: % high income per cluster."""
    fig, ax = plt.subplots(figsize=(6, 4))
    clusters = profile_df.index.astype(str)
    pcts = profile_df['pct_high_income'] * 100
    colors = ['#d62728' if p < 20 else '#2ca02c' if p > 40 else '#ff7f0e'
              for p in pcts]
    ax.bar(clusters, pcts, color=colors)
    ax.set_xlabel('Cluster')
    ax.set_ylabel('% Earning ≥$50K')
    ax.set_title('Income Distribution by Cluster')
    ax.axhline(y=pcts.mean(), linestyle='--', color='grey', label='Overall avg')
    ax.legend()
    plt.tight_layout()
    plt.savefig('cluster_income.png', dpi=150)
    print("  → Saved: cluster_income.png")
    plt.close()


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',    default='census-bureau.data')
    parser.add_argument('--columns', default='census-bureau.columns')
    parser.add_argument('--k',       type=int, default=None,
                        help='Fix number of clusters (skip auto-selection)')
    args = parser.parse_args()

    print("Loading data …")
    df = load_data(args.data, args.columns)
    weights = df['weight'].fillna(1.0).values
    print(f"  Rows: {len(df):,}")

    X = df.drop(columns=[LABEL_COL] + DROP_COLS, errors='ignore')
    cat_cols = [c for c in X.columns if c not in NUMERIC_COLS]
    num_cols = [c for c in X.columns if c in NUMERIC_COLS]

    print("Preprocessing …")
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_transformed = preprocessor.fit_transform(X)
    print(f"  Transformed shape: {X_transformed.shape}")

    if args.k is None:
        print("\nFinding optimal k (elbow + silhouette on sample) …")
        best_k = find_optimal_k(X_transformed)
        print(f"\n  → Best k by silhouette: {best_k}")
    else:
        best_k = args.k
        print(f"\n  → Using fixed k={best_k}")

    km, labels = fit_kmeans(X_transformed, best_k)

    print("\nBuilding cluster profiles …")
    profile_df = profile_clusters(df, labels, weights)

    print("\n" + "="*70)
    print("CLUSTER PROFILES")
    print("="*70)
    display_cols = (['n', 'pct_pop', 'pct_high_income'] +
                    [c for c in profile_df.columns if c.startswith('avg_')])
    print(profile_df[display_cols].to_string())

    print("\n\nCATEGORICAL MODES PER CLUSTER")
    print("-"*70)
    cat_display = [c for c in profile_df.columns if c.startswith('top_')]
    print(profile_df[cat_display].to_string())

    # Marketing interpretation
    print("\n\nMARKETING SEGMENT LABELS")
    print("-"*70)
    for idx, row in profile_df.iterrows():
        inc  = row['pct_high_income']
        age  = row.get('avg_age', 0)
        wks  = row.get('avg_weeks worked in year', 0)
        wage = row.get('avg_wage per hour', 0)
        label = "High-Value Earners"     if inc  > 0.20 else \
                "Prime Workforce"        if inc  > 0.10 and wks > 40 else \
                "Salaried Professionals" if wage > 80   and wks > 38 else \
                "Full-Time Workforce"    if wks  > 38 else \
                "Youth / Dependents"     if wks  < 10 else \
                "Part-Time / Mixed"      if wks  < 32 else \
                "Fixed-Income / Retired"
        print(f"  Cluster {idx}: {label:30s} | "
              f"high-income={inc:.1%} | avg_age={age:.0f} | wks_worked={wks:.0f}")

    plot_pca(X_transformed, labels)
    plot_cluster_profiles(profile_df)
    plot_income_distribution(profile_df)

    print("\nDone. Output files saved.")


if __name__ == '__main__':
    main()
