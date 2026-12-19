from collections import Counter
from itertools import combinations
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "online_retail_II.xlsx"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"


@st.cache_data(show_spinner=False)
def load_transactions():
    sheets = pd.read_excel(
        DATA_PATH,
        sheet_name=["Year 2009-2010", "Year 2010-2011"],
    )
    frames = list(sheets.values())
    df = pd.concat(frames, ignore_index=True)

    df.columns = [
        "invoice", "stock_code", "description", "quantity",
        "invoice_date", "price", "customer_id", "country",
    ]
    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["description"] = df["description"].astype(str).str.strip()
    df.loc[df["description"].str.upper().eq("NAN"), "description"] = pd.NA
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce")

    df = df.drop_duplicates()

    explicit_non_merchandise = {
        "ADJUST", "ADJUST2", "BANK CHARGES", "C2", "CRUK", "D", "DOT",
        "M", "PADS", "POST", "S", "SP1002",
    }
    df["is_cancelled"] = df["invoice"].str.startswith("C")
    df["is_return"] = df["is_cancelled"] | (df["quantity"] < 0)
    df["is_valid_purchase"] = (
        df["customer_id"].notna()
        & ~df["is_cancelled"]
        & (df["quantity"] > 0)
        & (df["price"] > 0)
        & ~df["stock_code"].isin(explicit_non_merchandise)
        & df["invoice_date"].notna()
    )
    df["line_value"] = df["quantity"] * df["price"]
    df["customer_id"] = df["customer_id"].astype("Int64").astype(str)
    df["customer_id"] = df["customer_id"].replace("<NA>", pd.NA)

    purchases = df[df["is_valid_purchase"]].copy()
    return df, purchases


@st.cache_resource(show_spinner=False)
def load_artifacts():
    artifacts = {}

    customer_path = PROJECT_DIR / "segmented_customers_output.csv"
    if customer_path.exists():
        artifacts["customers"] = pd.read_csv(customer_path)
        artifacts["customers"]["customer_id"] = artifacts["customers"]["customer_id"].astype(str)

    profile_path = ARTIFACT_DIR / "segment_profiles.csv"
    if profile_path.exists():
        artifacts["profiles"] = pd.read_csv(profile_path)

    for name, filename in [
        ("popularity", "popularity_ranking.csv"),
        ("warm_metrics", "warm_recommendation_metrics.csv"),
        ("cold_metrics", "cold_recommendation_metrics.csv"),
        ("segment_metrics", "segment_recommendation_metrics.csv"),
        ("warm_results", "warm_recommendation_results.csv"),
        ("cold_results", "cold_recommendation_results.csv"),
        ("train_interactions", "train_interactions.csv"),
    ]:
        path = ARTIFACT_DIR / filename
        artifacts[name] = pd.read_csv(path) if path.exists() else None

    for name, filename in [
        ("train_matrix", "train_user_item_matrix.joblib"),
        ("binary_matrix", "train_binary_matrix.joblib"),
        ("similarity", "item_similarity_matrix.joblib"),
        ("product_lookup", "product_lookup.joblib"),
        ("popularity_ranking", "popularity_ranking.joblib"),
    ]:
        path = ARTIFACT_DIR / filename
        artifacts[name] = joblib.load(path) if path.exists() else None

    metadata_path = ARTIFACT_DIR / "model_metadata.json"
    if metadata_path.exists():
        import json
        with open(metadata_path, "r", encoding="utf-8") as file:
            artifacts["metadata"] = json.load(file)

    return artifacts


@st.cache_data(show_spinner=False)
def get_product_table(purchases):
    products = purchases.groupby(["stock_code", "description"], dropna=False).agg(
        invoices=("invoice", "nunique"),
        quantity_sold=("quantity", "sum"),
        revenue=("line_value", "sum"),
        customers=("customer_id", "nunique"),
    ).reset_index()
    products["description"] = products["description"].fillna(
        products["stock_code"].map(str)
    )
    return products


@st.cache_data(show_spinner=False)
def get_top_pairs(purchases, limit=15):
    baskets = purchases.groupby("invoice")["stock_code"].apply(
        lambda values: sorted(set(values.dropna()))
    )
    counter = Counter()
    for items in baskets:
        if len(items) > 1:
            counter.update(combinations(items, 2))

    rows = [
        {"stock_code_a": pair[0], "stock_code_b": pair[1], "count": count}
        for pair, count in counter.most_common(limit)
    ]
    return pd.DataFrame(rows)


def filter_transactions(purchases, start_date, end_date, country):
    filtered = purchases[
        (purchases["invoice_date"].dt.date >= start_date)
        & (purchases["invoice_date"].dt.date <= end_date)
    ].copy()
    if country != "All countries":
        filtered = filtered[filtered["country"] == country]
    return filtered
