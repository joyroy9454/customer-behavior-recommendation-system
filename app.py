import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard_data import (
    filter_transactions,
    get_product_table,
    get_top_pairs,
    load_artifacts,
    load_transactions,
)


st.set_page_config(
    page_title="Retail Analytics & Recommender",
    page_icon="R",
    layout="wide",
)


st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_monthly(purchases):
    data = purchases.copy()
    data["month"] = data["invoice_date"].dt.to_period("M").astype(str)
    return data.groupby("month").agg(
        revenue=("line_value", "sum"),
        orders=("invoice", "nunique"),
        customers=("customer_id", "nunique"),
    ).reset_index()


@st.cache_data(show_spinner=False)
def load_country_summary(purchases):
    return purchases.groupby("country").agg(
        revenue=("line_value", "sum"),
        orders=("invoice", "nunique"),
        customers=("customer_id", "nunique"),
    ).reset_index()


def format_currency(value):
    return f"£{value:,.0f}"


def get_recommendations(customer_id, k=10):
    artifacts = st.session_state.artifacts
    train_matrix = artifacts["train_matrix"]
    binary_matrix = artifacts["binary_matrix"]
    similarity = artifacts["similarity"]
    popularity = artifacts["popularity_ranking"]
    lookup = artifacts["product_lookup"]

    if train_matrix is None or binary_matrix is None or similarity is None:
        return pd.DataFrame(), "Unavailable"

    customer_id = str(customer_id)
    if customer_id not in train_matrix.index:
        selected = popularity.head(k) if popularity is not None else pd.DataFrame()
        if selected.empty:
            return pd.DataFrame(), "Cold-start popularity"
        return pd.DataFrame({
            "Stock Code": selected["stock_code"].tolist(),
            "Description": selected["description"].tolist(),
            "Score": selected["popularity_score"].astype(float).tolist(),
            "Type": "Cold-start popularity",
            "Explanation": ["Popular among customers in the training period"] * len(selected),
        }), "Cold-start popularity"

    customer_history = train_matrix.loc[customer_id]
    purchased = customer_history[customer_history > 0].index
    if len(purchased) < 2:
        selected = popularity.head(k) if popularity is not None else pd.DataFrame()
        if selected.empty:
            return pd.DataFrame(), "Insufficient history popularity"
        purchased_codes = set(purchased)
        selected = selected[~selected["stock_code"].isin(purchased_codes)].head(k)
        return pd.DataFrame({
            "Stock Code": selected["stock_code"].tolist(),
            "Description": selected["description"].tolist(),
            "Score": selected["popularity_score"].astype(float).tolist(),
            "Type": "Insufficient-history popularity",
            "Explanation": ["Fallback used because the customer has fewer than two training products"] * len(selected),
        }), "Insufficient-history popularity"

    weights = customer_history.loc[purchased]
    sub_similarity = similarity.loc[purchased]
    scores = sub_similarity.mul(weights, axis=0).sum(axis=0)
    scores = scores.drop(labels=purchased, errors="ignore")
    scores = scores[scores > 0].sort_values(ascending=False)

    rows = []
    for item, score in scores.head(k).items():
        contributions = sub_similarity[item].mul(weights)
        contributor = contributions.idxmax()
        similarity_value = sub_similarity.loc[contributor, item]
        rows.append({
            "Stock Code": item,
            "Description": lookup.get(item, "Unknown"),
            "Score": float(score),
            "Type": "Personalized",
            "Explanation": (
                f"Similar to {lookup.get(contributor, contributor)} "
                f"(cosine similarity {similarity_value:.3f})"
            ),
        })

    remaining = k - len(rows)
    if remaining > 0:
        recommended_codes = {row["Stock Code"] for row in rows}
        excluded = set(purchased) | recommended_codes
        if popularity is not None:
            fallback = popularity[
                ~popularity["stock_code"].isin(excluded)
            ].head(remaining)
            for _, row in fallback.iterrows():
                rows.append({
                    "Stock Code": row["stock_code"],
                    "Description": row["description"],
                    "Score": float(row["popularity_score"]),
                    "Type": "Popularity fallback",
                    "Explanation": "Fills remaining positions after positive-similarity candidates",
                })

    return pd.DataFrame(rows), "Personalized with fallback" if remaining > 0 else "Personalized"


st.title("Retail Intelligence")
st.caption("Customer analytics and personalized recommendations from Online Retail II.")
with st.sidebar:
    st.markdown("## Retail Intelligence")
    page = st.radio(
        "Navigation",
        [
            "Business Overview",
            "Customer Explorer",
            "Customer Segments",
            "Product Performance",
            "Recommendation Engine",
            "Recommendation Quality",
        ],
        label_visibility="collapsed",
    )

with st.spinner("Loading transactions and recommendation artifacts. The first load may take a little while."):
    df_all, purchases = load_transactions()
    artifacts = load_artifacts()

st.session_state.artifacts = artifacts
with st.sidebar:
    st.divider()
    st.markdown("### Filters")
    min_date = purchases["invoice_date"].min().date()
    max_date = purchases["invoice_date"].max().date()
    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    countries = ["All countries"] + sorted(
        purchases["country"].dropna().astype(str).unique()
    )
    country = st.selectbox("Country", countries)


filtered = filter_transactions(purchases, start_date, end_date, country)
customers = artifacts["customers"]
products = get_product_table(filtered)


if page == "Business Overview":
    st.title("Business Performance")
    st.caption("Actual eligible purchase transactions, excluding cancellations, returns, invalid prices and non-merchandise codes.")

    col1, col2 = st.columns(2)
    col1.metric("Revenue", format_currency(filtered["line_value"].sum()))
    col2.metric("Orders", f"{filtered['invoice'].nunique():,}")
    col3, col4 = st.columns(2)
    col3.metric("Customers", f"{filtered['customer_id'].nunique():,}")
    col4.metric("Products", f"{filtered['stock_code'].nunique():,}")

    monthly = load_monthly(filtered)
    if not monthly.empty:
        fig = px.line(
            monthly, x="month", y="revenue",
            markers=True, title="Monthly eligible revenue",
        )
        fig.update_layout(xaxis_title="Month", yaxis_title="Revenue")
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        country_summary = load_country_summary(filtered).sort_values("revenue", ascending=False).head(10)
        fig = px.bar(
            country_summary, x="revenue", y="country",
            orientation="h", title="Top countries by revenue",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, width="stretch")
    with right:
        order_summary = monthly.sort_values("month")
        fig = px.bar(
            order_summary, x="month", y="orders",
            title="Monthly purchase orders",
        )
        st.plotly_chart(fig, width="stretch")


elif page == "Customer Explorer":
    st.title("Customer Explorer")
    st.caption("Search actual customer profiles and their complete eligible purchase history.")

    if customers is None or customers.empty:
        st.warning("Segmentation customer file is unavailable.")
    else:
        customer_ids = sorted(customers["customer_id"].unique())
        selected_id = st.selectbox("Customer", customer_ids)
        customer = customers[customers["customer_id"] == selected_id].iloc[0]
        history = purchases[purchases["customer_id"] == selected_id].copy()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Recency", f"{int(customer['recency'])} days")
        col2.metric("Frequency", f"{int(customer['frequency'])} invoices")
        col3.metric("Monetary", format_currency(customer["monetary"]))
        col4.metric("Segment", customer["segment_name"])

        left, right = st.columns(2)
        with left:
            st.markdown("### Customer profile")
            profile_fields = {
                "First purchase": customer.get("first_purchase_date"),
                "Last purchase": customer.get("last_purchase_date"),
                "Tenure": f"{int(customer.get('customer_tenure_days', 0))} days",
                "Average order value": format_currency(customer.get("avg_order_value", 0)),
                "Average units per invoice": f"{float(customer.get('avg_units_per_invoice', 0)):,.1f}",
            }
            st.dataframe(
                pd.DataFrame(profile_fields.items(), columns=["Metric", "Value"]),
                width="stretch",
                hide_index=True,
            )
        with right:
            if not history.empty:
                monthly_customer = history.copy()
                monthly_customer["month"] = monthly_customer["invoice_date"].dt.to_period("M").astype(str)
                monthly_customer = monthly_customer.groupby("month").agg(
                    revenue=("line_value", "sum")
                ).reset_index()
                fig = px.line(monthly_customer, x="month", y="revenue", markers=True)
                fig.update_layout(title="Monthly customer spending", xaxis_title="Month", yaxis_title="Revenue")
                st.plotly_chart(fig, width="stretch")

        st.markdown("### Purchase history")
        if history.empty:
            st.info("No eligible purchase history is available for this customer.")
        else:
            history_table = history.sort_values("invoice_date", ascending=False)[
                ["invoice", "invoice_date", "stock_code", "description", "quantity", "price", "line_value"]
            ].copy()
            st.dataframe(history_table, width="stretch", hide_index=True)


elif page == "Customer Segments":
    st.title("Customer Segmentation")
    st.caption("Actual K-Means assignments and RFM profiles saved by the finalized notebook.")

    if customers is None or customers.empty:
        st.warning("Segmentation data is unavailable.")
    else:
        profiles = artifacts["profiles"]
        if profiles is not None:
            st.markdown("### Segment profiles")
            st.dataframe(
                profiles[
                    ["segment_name", "customer_count", "mean_recency",
                     "mean_frequency", "mean_monetary"]
                ].rename(columns={
                    "segment_name": "Segment",
                    "customer_count": "Customers",
                    "mean_recency": "Mean recency",
                    "mean_frequency": "Mean frequency",
                    "mean_monetary": "Mean monetary",
                }),
                width="stretch",
                hide_index=True,
            )

        segment_counts = customers["segment_name"].value_counts().reset_index()
        segment_counts.columns = ["Segment", "Customers"]
        fig = px.pie(
            segment_counts,
            names="Segment",
            values="Customers",
            title="Customer distribution",
        )
        st.plotly_chart(fig, width="stretch")

        segment_names = sorted(customers["segment_name"].dropna().unique())
        selected_segment = st.selectbox("Explore segment", segment_names)
        segment_customers = customers[
            customers["segment_name"] == selected_segment
        ].sort_values("monetary", ascending=False)
        st.dataframe(
            segment_customers[
                ["customer_id", "recency", "frequency", "monetary",
                 "customer_tenure_days", "avg_order_value"]
            ],
            width="stretch",
            hide_index=True,
        )


elif page == "Product Performance":
    st.title("Product Performance")
    st.caption("Product demand, revenue and co-purchase relationships from eligible transactions.")

    if products.empty:
        st.warning("No product records are available for the selected filters.")
    else:
        left, right = st.columns(2)
        with left:
            top_quantity = products.sort_values("quantity_sold", ascending=False).head(15)
            fig = px.bar(
                top_quantity, x="quantity_sold", y="description",
                orientation="h", title="Top products by quantity",
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, width="stretch")
        with right:
            top_revenue = products.sort_values("revenue", ascending=False).head(15)
            fig = px.bar(
                top_revenue, x="revenue", y="description",
                orientation="h", title="Top products by revenue",
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, width="stretch")

        st.markdown("### Product table")
        st.dataframe(
            products.sort_values("revenue", ascending=False),
            width="stretch",
            hide_index=True,
        )

        st.markdown("### Frequently co-purchased products")
        pair_table = get_top_pairs(filtered, 15)
        if pair_table.empty:
            st.info("No repeated two-product baskets were found in the selected filters.")
        else:
            lookup = artifacts["product_lookup"] or {}
            pair_table["Product A"] = pair_table["stock_code_a"].map(lookup)
            pair_table["Product B"] = pair_table["stock_code_b"].map(lookup)
            pair_table = pair_table[["Product A", "Product B", "count"]]
            pair_table.columns = ["Product A", "Product B", "Co-purchase count"]
            st.dataframe(pair_table, width="stretch", hide_index=True)


elif page == "Recommendation Engine":
    st.title("Personalized Recommendations")
    st.caption("Recommendations are generated from the saved item-similarity and popularity artifacts.")

    if customers is None or customers.empty:
        st.warning("Customer segmentation data is unavailable.")
    else:
        customer_ids = sorted(customers["customer_id"].unique())
        selected_id = st.selectbox("Select a real customer", customer_ids)
        k = st.selectbox("Number of recommendations", [5, 10], index=1)

        customer_history = purchases[
            purchases["customer_id"] == selected_id
        ].sort_values("invoice_date", ascending=False)
        recommendations, status = get_recommendations(selected_id, k)

        col1, col2 = st.columns([2, 1])
        with col1:
            if status.startswith("Cold-start") or status.startswith("Insufficient"):
                st.info(f"Recommendation mode: {status}")
            elif "fallback" in status.lower():
                st.warning(f"Recommendation mode: {status}")
            else:
                st.success(f"Recommendation mode: {status}")

            if recommendations.empty:
                st.warning("No recommendations are available from the loaded artifacts.")
            else:
                st.dataframe(
                    recommendations,
                    width="stretch",
                    hide_index=True,
                )

        with col2:
            st.markdown("### Recent purchases")
            if customer_history.empty:
                st.info("No eligible purchase history for this customer.")
            else:
                recent = customer_history[
                    ["invoice_date", "stock_code", "description", "quantity"]
                ].drop_duplicates().head(12)
                st.dataframe(recent, width="stretch", hide_index=True)


elif page == "Recommendation Quality":
    st.title("Recommendation Quality")
    st.caption("Warm-start and cold-start evaluation are reported separately.")

    warm_metrics = artifacts["warm_metrics"]
    cold_metrics = artifacts["cold_metrics"]
    segment_metrics = artifacts["segment_metrics"]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Warm-start metrics")
        if warm_metrics is None:
            st.warning("Warm-start metrics are unavailable.")
        else:
            st.dataframe(warm_metrics, width="stretch", hide_index=True)
    with col2:
        st.markdown("### Cold-start metrics")
        if cold_metrics is None:
            st.warning("Cold-start metrics are unavailable.")
        else:
            st.dataframe(cold_metrics, width="stretch", hide_index=True)

    if segment_metrics is not None:
        st.markdown("### Segment-level warm-start metrics")
        st.dataframe(segment_metrics, width="stretch", hide_index=True)

    metadata = artifacts.get("metadata", {})
    st.markdown("### Evaluation and limitations")
    st.markdown(
        f"""
        - Temporal cutoff: `{metadata.get('temporal_cutoff', 'Unavailable')}`
        - Warm-start evaluation users: `{metadata.get('warm_evaluation_customer_count', 'Unavailable')}`
        - Cold-start evaluation users: `{metadata.get('cold_evaluation_customer_count', 'Unavailable')}`
        - Catalog size: `{metadata.get('catalog_size', 'Unavailable')}`
        - Personalized CF catalog coverage: `{metadata.get('personalized_cf_coverage_percent', 'Unavailable')}%`
        - Random seed: `{metadata.get('random_seed', 'Unavailable')}`
        """
    )
