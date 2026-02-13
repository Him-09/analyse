"""
Personne 2 — Enhanced Nettoyage + Visualisation + Feature Engineering
Reads  : data/products.csv  (scraped from Jumia.ma)
Outputs: data/products_clean.csv   (cleaned dataset with engineered features)
         figures/*.png              (required plots)
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")  # headless backend for saving figures

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    print(f"Columns: {list(df.columns)}")
    return df


# ─── NETTOYAGE ──────────────────────────────────────────────
def clean(df: pd.DataFrame) -> pd.DataFrame:
    print("\n=== NETTOYAGE ===")

    # 1. Doublons
    n_dup = df.duplicated().sum()
    print(f"Doublons trouvés : {n_dup}")
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Valeurs manquantes
    missing = df.isnull().sum()
    print(f"Valeurs manquantes par colonne :\n{missing}")
    for col in ["price", "old_price", "discount", "rating", "num_reviews"]:
        if col in df.columns and df[col].isnull().any():
            fill_val = 0
            df[col] = df[col].fillna(fill_val)
            print(f"  → {col}: rempli avec {fill_val}")
    if "category" in df.columns and df["category"].isnull().any():
        df["category"] = df["category"].fillna("Unknown")
    if "brand" in df.columns and df["brand"].isnull().any():
        df["brand"] = df["brand"].fillna("Generic")
    if "name" in df.columns and df["name"].isnull().any():
        df["name"] = df["name"].fillna("Unknown")
    if "description" in df.columns and df["description"].isnull().any():
        df["description"] = df["description"].fillna("")

    # 3. Conversion types
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    df["old_price"] = pd.to_numeric(df.get("old_price", 0), errors="coerce").fillna(0.0)
    df["discount"] = pd.to_numeric(df.get("discount", 0), errors="coerce").fillna(0).astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0.0)
    df["num_reviews"] = pd.to_numeric(df["num_reviews"], errors="coerce").fillna(0).astype(int)

    # 4. Remove products with price=0 (invalid)
    before = len(df)
    df = df[df["price"] > 0].reset_index(drop=True)
    removed = before - len(df)
    if removed > 0:
        print(f"  → Supprimé {removed} produits avec prix=0")

    # 5. Outlier handling via IQR (cap extreme prices)
    Q1 = df["price"].quantile(0.05)
    Q3 = df["price"].quantile(0.95)
    IQR = Q3 - Q1
    lower = max(0, Q1 - 1.5 * IQR)
    upper = Q3 + 1.5 * IQR
    n_outliers = ((df["price"] < lower) | (df["price"] > upper)).sum()
    df["price"] = df["price"].clip(lower=lower, upper=upper)
    print(f"  → Outliers prix capés (IQR): {n_outliers} valeurs ajustées")

    print(f"\nAprès nettoyage : {len(df)} lignes, {len(df.columns)} colonnes")
    print(df.describe())
    return df


# ─── VISUALISATIONS ─────────────────────────────────────────
def generate_figures(df: pd.DataFrame, fig_dir: str):
    print(f"\n=== VISUALISATIONS → {fig_dir}/ ===")
    os.makedirs(fig_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Histogramme des prix
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["price"], bins=25, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(df["price"].median(), color="red", linestyle="--",
               label=f'Médiane: {df["price"].median():.0f} Dhs')
    ax.set_title("Distribution des prix", fontsize=14)
    ax.set_xlabel("Prix (Dhs)")
    ax.set_ylabel("Fréquence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "hist_prix.png"), dpi=150)
    plt.close(fig)
    print("  ✔ hist_prix.png")

    # 2. Distribution des ratings
    fig, ax = plt.subplots(figsize=(8, 5))
    # Bin ratings into groups: 0, (0-2], (2-3], (3-4], (4-5]
    bins = [0, 0.1, 2, 3, 4, 5]
    labels = ["No rating", "0-2", "2-3", "3-4", "4-5"]
    df["_rating_bin"] = pd.cut(df["rating"], bins=bins, labels=labels, include_lowest=True)
    rating_counts = df["_rating_bin"].value_counts().reindex(labels)
    colors = ["#cccccc", "#ff6b6b", "#ffa07a", "#90ee90", "#3cb371"]
    ax.bar(rating_counts.index, rating_counts.values, color=colors, edgecolor="white")
    ax.set_title("Distribution des ratings", fontsize=14)
    ax.set_xlabel("Rating (étoiles)")
    ax.set_ylabel("Nombre de produits")
    for x, v in zip(rating_counts.index, rating_counts.values):
        if v > 0:
            ax.text(x, v + 2, str(v), ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "dist_ratings.png"), dpi=150)
    plt.close(fig)
    df.drop(columns=["_rating_bin"], inplace=True)
    print("  ✔ dist_ratings.png")

    # 3. Boxplot prix vs catégorie
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="category", y="price", hue="category", ax=ax,
                palette="Set2", legend=False)
    ax.set_title("Prix par catégorie", fontsize=14)
    ax.set_xlabel("Catégorie")
    ax.set_ylabel("Prix (Dhs)")
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "boxplot_prix_categorie.png"), dpi=150)
    plt.close(fig)
    print("  ✔ boxplot_prix_categorie.png")

    # 4. Heatmap corrélation (all numeric features)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, square=True,
                linewidths=0.5, vmin=-1, vmax=1)
    ax.set_title("Matrice de corrélation", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "heatmap_correlation.png"), dpi=150)
    plt.close(fig)
    print("  ✔ heatmap_correlation.png")

    # 5. Scatter: price vs num_reviews colored by rating
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(df["price"], df["num_reviews"], c=df["rating"],
                         cmap="RdYlGn", alpha=0.7, edgecolors="k", s=50)
    plt.colorbar(scatter, ax=ax, label="Rating")
    ax.set_title("Prix vs Nombre d'avis (couleur = rating)", fontsize=14)
    ax.set_xlabel("Prix (Dhs)")
    ax.set_ylabel("Nombre d'avis")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "scatter_price_reviews.png"), dpi=150)
    plt.close(fig)
    print("  ✔ scatter_price_reviews.png")

    # 6. Category distribution pie chart
    fig, ax = plt.subplots(figsize=(7, 7))
    cat_counts = df["category"].value_counts()
    ax.pie(cat_counts.values, labels=cat_counts.index, autopct="%1.1f%%",
           colors=sns.color_palette("Set2"), startangle=90)
    ax.set_title("Répartition par catégorie", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "pie_categories.png"), dpi=150)
    plt.close(fig)
    print("  ✔ pie_categories.png")


# ─── FEATURE ENGINEERING ────────────────────────────────────
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    print("\n=== FEATURE ENGINEERING ===")

    # Log transformations
    df["log_price"] = np.log1p(df["price"])
    df["log_num_reviews"] = np.log1p(df["num_reviews"])
    print("  ✔ log1p(price)  → log_price")
    print("  ✔ log1p(num_reviews) → log_num_reviews")

    # Description length (number of characters)
    if "description" in df.columns:
        df["desc_length"] = df["description"].str.len().fillna(0).astype(int)
        print("  ✔ len(description) → desc_length")
    else:
        df["desc_length"] = 0

    # Has discount flag
    df["has_discount"] = (df["discount"] > 0).astype(int)
    print("  ✔ discount > 0 → has_discount")

    # Price savings (old_price - price, 0 if no old_price)
    df["price_savings"] = np.where(df["old_price"] > 0,
                                    df["old_price"] - df["price"], 0)
    df["price_savings"] = df["price_savings"].clip(lower=0)
    print("  ✔ old_price - price → price_savings")

    # Price per review (engagement efficiency)
    df["price_per_review"] = np.where(
        df["num_reviews"] > 0,
        df["price"] / df["num_reviews"],
        df["price"]  # if 0 reviews, use price itself
    )
    print("  ✔ price / num_reviews → price_per_review")

    # Review density: reviews relative to category median
    cat_median_reviews = df.groupby("category")["num_reviews"].transform("median")
    df["review_density"] = np.where(
        cat_median_reviews > 0,
        df["num_reviews"] / cat_median_reviews,
        0
    )
    print("  ✔ reviews / category_median_reviews → review_density")

    # Price rank within category (percentile)
    df["price_rank"] = df.groupby("category")["price"].rank(pct=True)
    print("  ✔ price percentile within category → price_rank")

    # Rating × reviews interaction (overall popularity score)
    df["popularity_score"] = df["rating"] * df["log_num_reviews"]
    print("  ✔ rating × log_num_reviews → popularity_score")

    # Is budget product (bottom 25% price in category)
    df["is_budget"] = (df["price_rank"] <= 0.25).astype(int)
    print("  ✔ price_rank <= 0.25 → is_budget")

    # Is premium product (top 25% price in category)
    df["is_premium"] = (df["price_rank"] >= 0.75).astype(int)
    print("  ✔ price_rank >= 0.75 → is_premium")

    print(f"\n  Total features: {len(df.columns)} columns")
    return df


# ─── MAIN ───────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Enhanced data cleaning + feature engineering")
    parser.add_argument("--input", default="data/products.csv", help="Raw CSV")
    parser.add_argument("--output", default="data/products_clean.csv", help="Cleaned CSV")
    parser.add_argument("--fig-dir", default="figures", help="Folder for figures")
    args = parser.parse_args()

    df = load_data(args.input)
    df = clean(df)
    generate_figures(df, args.fig_dir)
    df = feature_engineering(df)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\n✅ Cleaned dataset saved to {args.output} ({len(df)} rows, {len(df.columns)} cols)")


if __name__ == "__main__":
    main()
