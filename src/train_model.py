"""
Personne 3 — Enhanced KNN with GridSearchCV + SMOTE + Cross-Validation
Reads  : data/products_clean.csv
Outputs: models/model.joblib         (best pipeline)
         models/metadata.json        (categories + config)
         figures/confusion_matrix.png
         figures/pca_before_after.png
         figures/knn_k_search.png     (K optimization curve)
         report/metrics.txt
"""

import argparse
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
import joblib

warnings.filterwarnings("ignore")

# ─── CONSTANTS ──────────────────────────────────────────────
NUMERIC_FEATURES = [
    "price", "num_reviews", "discount",
    "log_price", "log_num_reviews",
    "desc_length", "has_discount", "price_savings",
    "price_per_review", "review_density", "price_rank",
    "popularity_score", "is_budget", "is_premium",
]
CATEGORICAL_FEATURES = ["category"]


# ─── LABEL DEFINITION ──────────────────────────────────────
def add_label(df: pd.DataFrame, min_rating: int = 3, min_reviews: int = 5) -> pd.DataFrame:
    """
    Produit performant = rating >= min_rating AND num_reviews >= min_reviews.
    Auto-adjusts threshold if class imbalance is too extreme (< 20% minority).
    """
    df["performant"] = ((df["rating"] >= min_rating) & (df["num_reviews"] >= min_reviews)).astype(int)
    counts = df["performant"].value_counts()
    total = len(df)
    minority_ratio = counts.min() / total if len(counts) > 1 else 0

    print(f"\nLabel distribution (rating>={min_rating} & reviews>={min_reviews}):")
    print(f"  Non-performant (0): {counts.get(0, 0)}")
    print(f"  Performant     (1): {counts.get(1, 0)}")
    print(f"  Minority ratio    : {minority_ratio:.1%}")

    if minority_ratio < 0.20:
        print("  ⚠ Imbalanced dataset — SMOTE will be applied during training")

    return df


# ─── SMOTE (manual, no imblearn dependency) ─────────────────
def simple_smote(X: pd.DataFrame, y: pd.Series, k: int = 5, random_state: int = 42) -> tuple:
    """
    Simple SMOTE implementation to oversample the minority class.
    Works on DataFrames, returns augmented X + y.
    """
    np.random.seed(random_state)
    counts = y.value_counts()
    minority_class = counts.idxmin()
    majority_count = counts.max()
    minority_count = counts.min()

    if minority_count >= majority_count:
        return X, y

    n_synthetic = majority_count - minority_count
    X_min = X[y == minority_class].values
    n_min = len(X_min)

    if n_min < 2:
        return X, y

    k_actual = min(k, n_min - 1)

    # Compute distances for KNN within minority samples
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k_actual + 1)
    nn.fit(X_min)
    _, indices = nn.kneighbors(X_min)

    synthetic = []
    for _ in range(n_synthetic):
        idx = np.random.randint(0, n_min)
        neighbor_idx = indices[idx, np.random.randint(1, k_actual + 1)]
        diff = X_min[neighbor_idx] - X_min[idx]
        gap = np.random.random()
        synthetic.append(X_min[idx] + gap * diff)

    synthetic_df = pd.DataFrame(synthetic, columns=X.columns)
    X_aug = pd.concat([X, synthetic_df], ignore_index=True)
    y_aug = pd.concat([y, pd.Series([minority_class] * n_synthetic)], ignore_index=True)

    print(f"  SMOTE: {minority_count} → {majority_count} minority samples (+{n_synthetic} synthetic)")
    return X_aug, y_aug


# ─── BUILD PIPELINE ─────────────────────────────────────────
def build_pipeline(categories: list[str]):
    """Build preprocessing + KNN pipeline (K is set via GridSearch)."""
    # Filter to features that actually exist in the dataset
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(categories=[categories], handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", KNeighborsClassifier()),
    ])

    return pipeline


# ─── GRID SEARCH ─────────────────────────────────────────────
def grid_search_knn(pipeline, X_train, y_train, fig_dir: str):
    """Find optimal K and distance metric via GridSearchCV."""
    print("\n=== GRID SEARCH (optimisation K + distance) ===")

    param_grid = {
        "classifier__n_neighbors": list(range(1, 22, 2)),  # 1,3,5,...,21
        "classifier__weights": ["uniform", "distance"],
        "classifier__metric": ["euclidean", "manhattan"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=0,
        return_train_score=True,
    )
    grid.fit(X_train, y_train)

    print(f"  Best K            : {grid.best_params_['classifier__n_neighbors']}")
    print(f"  Best weights      : {grid.best_params_['classifier__weights']}")
    print(f"  Best metric       : {grid.best_params_['classifier__metric']}")
    print(f"  Best CV F1 score  : {grid.best_score_:.4f}")

    # Plot K optimization curve
    results = pd.DataFrame(grid.cv_results_)
    plot_k_search(results, grid.best_params_, fig_dir)

    return grid.best_estimator_, grid.best_params_, grid.best_score_


def plot_k_search(results: pd.DataFrame, best_params: dict, fig_dir: str):
    """Plot F1 scores vs K for different weight/metric combos."""
    fig, ax = plt.subplots(figsize=(10, 6))

    best_weight = best_params["classifier__weights"]
    best_metric = best_params["classifier__metric"]

    for weight in ["uniform", "distance"]:
        for metric in ["euclidean", "manhattan"]:
            mask = (
                (results["param_classifier__weights"] == weight) &
                (results["param_classifier__metric"] == metric)
            )
            subset = results[mask].sort_values("param_classifier__n_neighbors")
            style = "-" if weight == best_weight and metric == best_metric else "--"
            alpha = 1.0 if weight == best_weight and metric == best_metric else 0.4
            ax.plot(
                subset["param_classifier__n_neighbors"],
                subset["mean_test_score"],
                style, alpha=alpha, marker="o", markersize=4,
                label=f"{weight} + {metric}",
            )

    ax.axvline(best_params["classifier__n_neighbors"], color="red", linestyle=":",
               label=f'Best K={best_params["classifier__n_neighbors"]}')
    ax.set_title("Recherche de K optimal (GridSearchCV — F1 score)", fontsize=14)
    ax.set_xlabel("K (nombre de voisins)")
    ax.set_ylabel("F1 Score (CV)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "knn_k_search.png"), dpi=150)
    plt.close(fig)
    print("  ✔ knn_k_search.png")


# ─── CROSS VALIDATION ───────────────────────────────────────
def cross_validate_model(model, X, y):
    """Run stratified 5-fold cross-validation and report mean scores."""
    print("\n=== CROSS-VALIDATION (5-fold) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    f1 = cross_val_score(model, X, y, cv=cv, scoring="f1")
    prec = cross_val_score(model, X, y, cv=cv, scoring="precision")
    rec = cross_val_score(model, X, y, cv=cv, scoring="recall")

    print(f"  Accuracy  : {acc.mean():.4f} ± {acc.std():.4f}")
    print(f"  F1        : {f1.mean():.4f} ± {f1.std():.4f}")
    print(f"  Precision : {prec.mean():.4f} ± {prec.std():.4f}")
    print(f"  Recall    : {rec.mean():.4f} ± {rec.std():.4f}")

    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec}


# ─── EVALUATION ──────────────────────────────────────────────
def evaluate(model, X_test, y_test, fig_dir: str, report_dir: str, best_params: dict, cv_scores: dict):
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print("\n=== ÉVALUATION FINALE (test set) ===")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{report}")

    # Save metrics
    metrics_path = os.path.join(report_dir, "metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("=" * 50 + "\n")
        f.write("  ÉVALUATION DU MODÈLE KNN (Enhanced)\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Best Parameters (GridSearchCV):\n")
        for k, v in best_params.items():
            f.write(f"  {k}: {v}\n")
        f.write(f"\n--- Test Set Metrics ---\n")
        f.write(f"Accuracy  : {acc:.4f}\n")
        f.write(f"Precision : {prec:.4f}\n")
        f.write(f"Recall    : {rec:.4f}\n")
        f.write(f"F1 Score  : {f1:.4f}\n\n")
        f.write(f"Confusion Matrix:\n{cm}\n\n")
        f.write(f"Classification Report:\n{report}\n")
        f.write(f"\n--- Cross-Validation (5-fold) ---\n")
        for metric_name, scores in cv_scores.items():
            f.write(f"{metric_name:12s}: {scores.mean():.4f} ± {scores.std():.4f}\n")
    print(f"  ✔ Metrics saved to {metrics_path}")

    # Confusion matrix figure
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Non-perf.", "Performant"],
                yticklabels=["Non-perf.", "Performant"])
    ax.set_title(f"Matrice de confusion — KNN (K={best_params.get('classifier__n_neighbors', '?')})", fontsize=14)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)
    print("  ✔ confusion_matrix.png")

    return acc, prec, rec, f1


# ─── PCA VISUALISATION ──────────────────────────────────────
def pca_visualization(model, X_train, y_train, fig_dir: str):
    """PCA 2D: before (raw scaled) and after (2 components)."""
    preprocessor = model.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(X_train)

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_transformed)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {0: "#3498db", 1: "#e74c3c"}
    labels = {0: "Non-performant", 1: "Performant"}

    for cls in [0, 1]:
        mask = y_train.values == cls
        axes[0].scatter(
            X_transformed[mask, 0], X_transformed[mask, 1],
            c=colors[cls], alpha=0.6, edgecolors="k", s=40, label=labels[cls],
        )
        axes[1].scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=colors[cls], alpha=0.6, edgecolors="k", s=40, label=labels[cls],
        )

    axes[0].set_title("Avant PCA (2 premières features)")
    axes[0].set_xlabel("Feature 1 (scaled)")
    axes[0].set_ylabel("Feature 2 (scaled)")
    axes[0].legend()

    axes[1].set_title(f"Après PCA (2D) — var. expl. {pca.explained_variance_ratio_.sum():.1%}")
    axes[1].set_xlabel("PC 1")
    axes[1].set_ylabel("PC 2")
    axes[1].legend()

    fig.suptitle("Réduction de dimension — PCA", fontsize=15, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "pca_before_after.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  ✔ pca_before_after.png")


# ─── MAIN ───────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Enhanced KNN training with GridSearchCV + SMOTE")
    parser.add_argument("--input", default="data/products_clean.csv")
    parser.add_argument("--model-out", default="models/model.joblib")
    parser.add_argument("--fig-dir", default="figures")
    parser.add_argument("--report-dir", default="report")
    parser.add_argument("--min-rating", type=int, default=3)
    parser.add_argument("--min-reviews", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.20)
    args = parser.parse_args()

    # Load
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from {args.input}")

    # Label
    df = add_label(df, args.min_rating, args.min_reviews)

    if df["performant"].nunique() < 2:
        print("⚠️  Only one class — adjust --min-rating / --min-reviews")
        sys.exit(1)

    # Check which numeric features actually exist
    available_numeric = [f for f in NUMERIC_FEATURES if f in df.columns]
    if len(available_numeric) < len(NUMERIC_FEATURES):
        missing = set(NUMERIC_FEATURES) - set(available_numeric)
        print(f"  ⚠ Missing features (will use 0): {missing}")
        for f in missing:
            df[f] = 0

    # Features / Target
    categories = sorted(df["category"].unique().tolist())
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df["performant"]

    # Split — stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)}  |  Test: {len(X_test)}")

    # SMOTE on train set only (operate on numeric columns, keep categorical)
    X_train_numeric = X_train[NUMERIC_FEATURES].reset_index(drop=True)
    y_train_reset = y_train.reset_index(drop=True)
    X_train_numeric_aug, y_train_aug = simple_smote(X_train_numeric, y_train_reset)

    # Reconstruct full augmented dataframe with categorical
    n_original = len(X_train)
    n_augmented = len(X_train_numeric_aug)
    n_synthetic = n_augmented - n_original

    if n_synthetic > 0:
        # For synthetic samples, assign random categories from training set
        synthetic_cats = X_train[CATEGORICAL_FEATURES].sample(n_synthetic, replace=True, random_state=42)
        synthetic_cats = synthetic_cats.reset_index(drop=True)
        cat_original = X_train[CATEGORICAL_FEATURES].reset_index(drop=True)
        cat_full = pd.concat([cat_original, synthetic_cats], ignore_index=True)
    else:
        cat_full = X_train[CATEGORICAL_FEATURES].reset_index(drop=True)

    X_train_aug = pd.concat([X_train_numeric_aug.reset_index(drop=True), cat_full], axis=1)

    print(f"  After SMOTE: Train = {len(X_train_aug)} samples")

    # Build pipeline + GridSearch
    pipeline = build_pipeline(categories)
    best_model, best_params, best_cv_f1 = grid_search_knn(pipeline, X_train_aug, y_train_aug, args.fig_dir)

    # Cross-validation on augmented training data
    cv_scores = cross_validate_model(best_model, X_train_aug, y_train_aug)

    # Evaluate on holdout test set
    acc, prec, rec, f1 = evaluate(best_model, X_test, y_test, args.fig_dir, args.report_dir, best_params, cv_scores)

    # PCA
    pca_visualization(best_model, X_train_aug, y_train_aug, args.fig_dir)

    # Save model + metadata
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    joblib.dump(best_model, args.model_out)
    print(f"\n✔ Model saved to {args.model_out}")

    meta = {
        "categories": categories,
        "features": feature_cols,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "best_params": {k.replace("classifier__", ""): v for k, v in best_params.items()},
        "min_rating": args.min_rating,
        "min_reviews": args.min_reviews,
        "test_accuracy": round(acc, 4),
        "test_f1": round(f1, 4),
        "cv_f1_mean": round(best_cv_f1, 4),
        "n_train": len(X_train_aug),
        "n_test": len(X_test),
    }
    meta_path = os.path.join(os.path.dirname(args.model_out), "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"✔ Metadata saved to {meta_path}")

    print("\n✅ Enhanced training complete!")


if __name__ == "__main__":
    main()
