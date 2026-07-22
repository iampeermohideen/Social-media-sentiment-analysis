import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Flipkart Dashboard", layout="wide")

# ---------- CUSTOM THEME ----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #eef2f3, #dfe9f3);
}

h1, h2, h3 {
    color: #2c3e50;
}

[data-testid="metric-container"] {
    background-color: #ffffff;
    border-radius: 12px;
    padding: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    text-align: center;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(to bottom, #1e3c72, #2a5298);
    color: white;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

.stButton>button {
    background-color: #2a5298;
    color: white;
    border-radius: 8px;
    height: 3em;
    width: 100%;
    border: none;
}

.stButton>button:hover {
    background-color: #1e3c72;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 10px;
}

.stTabs [aria-selected="true"] {
    background-color: #2a5298;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------- LOAD DATA ----------
@st.cache_data
def load_data():
    if os.path.exists("flipkart_preprocessed_data.csv"):
        df = pd.read_csv("flipkart_preprocessed_data.csv")
    elif os.path.exists("flipkart review.csv"):
        df = pd.read_csv("flipkart review.csv")
    else:
        st.error("❌ Dataset not found")
        st.stop()
    return df

df = load_data()

# ---------- CLEAN ----------
df.columns = df.columns.str.strip().str.lower()

product_col = None
review_col = None
rating_col = None
sentiment_col = None

for col in df.columns:
    if col in ["product_name", "product", "name"]:
        product_col = col
    if "review" in col:
        review_col = col
    if "rate" in col or "rating" in col:
        rating_col = col
    if "sentiment" in col:
        sentiment_col = col

# ---------- CREATE SENTIMENT ----------
if sentiment_col is None and rating_col is not None:

    df[rating_col] = pd.to_numeric(df[rating_col], errors="coerce")

    def get_sentiment(x):
        if x >= 4:
            return "positive"
        elif x == 3:
            return "neutral"
        else:
            return "negative"

    df["sentiment"] = df[rating_col].apply(get_sentiment)
    sentiment_col = "sentiment"

# ---------- NAVIGATION ----------
if "page" not in st.session_state:
    st.session_state.page = "home"

# ================= HOME =================
if st.session_state.page == "home":

    st.title("🏠 Home Page")
    st.subheader("Product Sentiment Analysis")

    if product_col:
        df[product_col] = df[product_col].astype(str)

        product_list = sorted(df[product_col].dropna().unique())

        selected_product = st.selectbox("Choose Product", product_list)

        if st.button("🚀 Analyze Product"):
            st.session_state.product = selected_product
            st.session_state.page = "analysis"
            st.rerun()

# ================= ANALYSIS =================
elif st.session_state.page == "analysis":

    selected_product = st.session_state.product
    filtered_df = df[df[product_col] == selected_product].copy()

    st.title(f"📊 {selected_product}")

    # ---------- KPIs ----------
    total = len(filtered_df)

    pos = len(filtered_df[filtered_df[sentiment_col] == "positive"])
    neg = len(filtered_df[filtered_df[sentiment_col] == "negative"])
    neu = len(filtered_df[filtered_df[sentiment_col] == "neutral"])

    score_map = {"positive": 1, "neutral": 0, "negative": -1}
    filtered_df["score"] = filtered_df[sentiment_col].map(score_map)

    avg_score = round(filtered_df["score"].mean(), 2)

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("📦 Total", total)
    c2.metric("😊 Positive", pos)
    c3.metric("😞 Negative", neg)
    c4.metric("😐 Neutral", neu)
    c5.metric("⭐ Avg Score", avg_score)

    st.divider()

    # ---------- TABS ----------
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Overview", "🔥 Heatmap", "☁ WordCloud", "📈 Trend"]
    )

    # ----- OVERVIEW -----
    with tab1:

        st.subheader("Sentiment Distribution")

        pie = px.pie(filtered_df, names=sentiment_col)
        st.plotly_chart(pie, use_container_width=True)

        st.subheader("Sentiment Count")

        count_df = filtered_df[sentiment_col].value_counts().reset_index()
        count_df.columns = ["Sentiment", "Count"]

        bar = px.bar(count_df, x="Sentiment", y="Count", color="Sentiment")
        st.plotly_chart(bar, use_container_width=True)

    # ----- HEATMAP -----
    with tab2:

        st.subheader("Heatmap (Rating vs Sentiment)")

        if rating_col:
            heat_data = pd.crosstab(filtered_df[rating_col], filtered_df[sentiment_col])

            fig, ax = plt.subplots()
            sns.heatmap(heat_data, annot=True, cmap="coolwarm", ax=ax)

            st.pyplot(fig)
        else:
            st.warning("Rating column not available")

    # ----- WORDCLOUD -----
    with tab3:

        st.subheader("WordCloud")

        if review_col:
            text = " ".join(filtered_df[review_col].dropna().astype(str))

            if text.strip():
                wc = WordCloud(
                    width=800,
                    height=400,
                    background_color="white"
                ).generate(text)

                plt.figure(figsize=(10, 4))
                plt.imshow(wc)
                plt.axis("off")

                st.pyplot(plt)
            else:
                st.warning("No meaningful text available")

    # ----- TREND -----
    with tab4:

        st.subheader("Sentiment Trend")

        trend = filtered_df[sentiment_col].value_counts().reset_index()
        trend.columns = ["Sentiment", "Count"]

        line = px.line(trend, x="Sentiment", y="Count", markers=True)
        st.plotly_chart(line, use_container_width=True)

    # ---------- TABLE ----------
    st.subheader("📝 Reviews")

    st.dataframe(
        filtered_df[[product_col, review_col, sentiment_col]].head(20),
        use_container_width=True
    )

    # ---------- BACK ----------
    if st.button("⬅ Back to Home"):
        st.session_state.page = "home"
        st.rerun()