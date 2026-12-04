
import streamlit as st
import requests
import pandas as pd
import xml.etree.ElementTree as ET
from transformers import pipeline
from urllib.parse import quote
import re

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MarketPulse AI",
    page_icon="📈",
    layout="wide"
)

st.title("📈 MarketPulse AI")

st.caption(
    "Financial News → Company Identification → "
    "FinBERT Sentiment → Market Implications"
)

st.info(
    "Uses real financial news from GDELT and Google News RSS, "
    "with FinBERT sentiment analysis. "
    "Educational research tool only — not investment advice."
)

# --------------------------------------------------
# COMPANY DATABASE / ENTITY LINKING
# --------------------------------------------------

COMPANIES = {
    "Apple": ["Apple", "AAPL"],
    "Microsoft": ["Microsoft", "MSFT"],
    "NVIDIA": ["NVIDIA", "NVDA"],
    "Tesla": ["Tesla", "TSLA"],
    "Amazon": ["Amazon", "AMZN"],
    "Alphabet (Google)": ["Alphabet", "Google", "GOOGL"],
    "Meta": ["Meta", "META"],
    "Infosys": ["Infosys", "INFY"],
    "TCS": ["Tata Consultancy Services", "TCS"],
    "Reliance Industries": ["Reliance Industries", "RELIANCE"]
}

# --------------------------------------------------
# FINBERT MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading FinBERT model...")
def load_model():
    return pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        top_k=None
    )

# --------------------------------------------------
# NEWS COLLECTION: GDELT + GOOGLE NEWS RSS
# --------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def fetch_news(company, max_records=15):

    aliases = COMPANIES.get(company, [company])
    aliases = [x.lower() for x in aliases]

    cleaned = []
    seen = set()

    # ==============================================
    # SOURCE 1: GDELT NEWS API
    # ==============================================

    try:
        params = {
            "query": f'"{company}"',
            "mode": "ArtList",
            "format": "json",
            "maxrecords": max_records,
            "sort": "DateDesc",
            "timespan": "7d"
        }

        response = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params=params,
            timeout=20
        )

        response.raise_for_status()

        articles = response.json().get("articles", [])

        for item in articles:

            title = (item.get("title") or "").strip()

            if not title:
                continue

            if not any(alias in title.lower() for alias in aliases):
                continue

            if title.lower() in seen:
                continue

            seen.add(title.lower())

            cleaned.append({
                "title": title,
                "source": item.get("domain", "Unknown"),
                "published": item.get("seendate", ""),
                "url": item.get("url", "")
            })

        if cleaned:
            return cleaned[:max_records], "GDELT"

    except requests.RequestException:
        pass

    except ValueError:
        pass

    # ==============================================
    # SOURCE 2: GOOGLE NEWS RSS FALLBACK
    # ==============================================

    try:

        query = quote(f'"{company}"')

        rss_url = (
            "https://news.google.com/rss/search?q="
            + query
            + "&hl=en-IN&gl=IN&ceid=IN:en"
        )

        response = requests.get(
            rss_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=20
        )

        response.raise_for_status()

        root = ET.fromstring(response.content)

        for item in root.findall(".//item"):

            title = (item.findtext("title") or "").strip()

            link = (item.findtext("link") or "").strip()

            published = (
                item.findtext("pubDate") or ""
            ).strip()

            source_tag = item.find("source")

            source = (
                source_tag.text
                if source_tag is not None
                else "Google News"
            )

            if not title:
                continue

            if title.lower() in seen:
                continue

            if not any(alias in title.lower() for alias in aliases):
                continue

            seen.add(title.lower())

            cleaned.append({
                "title": title,
                "source": source,
                "published": published,
                "url": link
            })

            if len(cleaned) >= max_records:
                break

        return cleaned, "Google News RSS"

    except Exception as e:

        raise RuntimeError(
            f"Both news sources failed. "
            f"GDELT was unavailable and Google News RSS "
            f"returned: {e}"
        )

# --------------------------------------------------
# MARKET IMPLICATION EXPLANATIONS
# --------------------------------------------------

def implication(label):

    if label == "positive":

        return (
            "Potentially supportive market signal. "
            "The headline may indicate positive earnings, "
            "business growth, favourable developments, "
            "or improving investor expectations. "
            "Verify using the full article and company fundamentals."
        )

    elif label == "negative":

        return (
            "Potential risk signal. "
            "The headline may indicate financial losses, "
            "regulatory pressure, weak business outlook, "
            "litigation, or operational concerns. "
            "Check the event's materiality and full context."
        )

    else:

        return (
            "Neutral or mixed market signal. "
            "The headline may be factual, balanced, "
            "or lack sufficient context to determine "
            "a positive or negative market impact."
        )

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("Analysis settings")

    selected = st.selectbox(
        "Choose a company",
        list(COMPANIES.keys())
    )

    custom = st.text_input(
        "Or enter another company name",
        placeholder="e.g. HDFC Bank"
    )

    company = custom.strip() or selected

    count = st.slider(
        "Maximum headlines",
        5,
        25,
        15
    )

    run = st.button(
        "Fetch news & analyse",
        type="primary",
        use_container_width=True
    )

# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

if run:

    try:

        # Fetch real news
        with st.spinner("Fetching financial news..."):

            headlines, news_source = fetch_news(
                company,
                count
            )

        if not headlines:

            st.warning(
                f"No relevant recent headlines found for {company}. "
                "Try another company."
            )

            st.stop()

        st.success(
            f"Retrieved {len(headlines)} real headlines "
            f"for {company} using {news_source}."
        )

        # Load FinBERT
        model = load_model()

        # Run sentiment analysis
        with st.spinner("Analysing headlines using FinBERT..."):

            texts = [
                article["title"][:512]
                for article in headlines
            ]

            predictions = model(texts)

        rows = []

        for article, scores in zip(headlines, predictions):

            best = max(
                scores,
                key=lambda x: x["score"]
            )

            sentiment = best["label"].lower()

            rows.append({

                **article,

                "sentiment": sentiment,

                "confidence": round(
                    float(best["score"]),
                    3
                ),

                "implication": implication(sentiment)

            })

        df = pd.DataFrame(rows)

        # ==========================================
        # SENTIMENT METRICS
        # ==========================================

        counts = df["sentiment"].value_counts()

        positive = int(counts.get("positive", 0))
        neutral = int(counts.get("neutral", 0))
        negative = int(counts.get("negative", 0))

        st.divider()

        st.subheader("Sentiment Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Positive headlines",
            positive
        )

        col2.metric(
            "Neutral headlines",
            neutral
        )

        col3.metric(
            "Negative headlines",
            negative
        )

        # ==========================================
        # SENTIMENT CHART
        # ==========================================

        st.divider()

        st.subheader(
            f"Sentiment Overview: {company}"
        )

        chart_data = pd.DataFrame(
            {
                "Headlines": [
                    positive,
                    neutral,
                    negative
                ]
            },
            index=[
                "Positive",
                "Neutral",
                "Negative"
            ]
        )

        st.bar_chart(chart_data)

        # ==========================================
        # HEADLINE LEVEL ANALYSIS
        # ==========================================

        st.divider()

        st.subheader("Headline-level Analysis")

        for row in rows:

            with st.expander(
                f"{row['sentiment'].upper()} · {row['title']}"
            ):

                st.write(
                    f"**Source:** {row['source']}"
                )

                st.write(
                    f"**Published:** {row['published']}"
                )

                st.write(
                    f"**Sentiment:** {row['sentiment'].upper()}"
                )

                st.write(
                    f"**FinBERT Confidence:** "
                    f"{row['confidence']:.1%}"
                )

                st.write(
                    f"**Possible Market Implication:** "
                    f"{row['implication']}"
                )

                if row["url"]:

                    st.markdown(
                        f"[Read Original Article]({row['url']})"
                    )

        # ==========================================
        # CSV DOWNLOAD
        # ==========================================

        st.divider()

        st.subheader("Export Results")

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Analysis as CSV",
            data=csv,
            file_name=(
                f"{re.sub(r'[^a-zA-Z0-9]+', '_', company)}"
                f"_sentiment.csv"
            ),
            mime="text/csv"
        )

        # ==========================================
        # PROJECT METHODOLOGY
        # ==========================================

        st.divider()

        st.caption(
            "Methodology: News collection using GDELT API "
            "with Google News RSS fallback, query-based "
            "company identification, FinBERT financial "
            "sentiment classification, and rule-based "
            "market implication generation."
        )

        st.caption(
            "Limitations: Company matching is keyword-based "
            "and does not perform full ticker-level entity "
            "disambiguation. Sentiment is based on headlines "
            "and does not predict stock prices."
        )

    except Exception as e:

        st.error(
            f"Analysis failed: {e}"
        )

# --------------------------------------------------
# INITIAL SCREEN
# --------------------------------------------------

else:

    st.markdown("### How MarketPulse AI Works")

    st.markdown("""
    **1. News Collection**

    Retrieves real financial news from GDELT.

    **2. Automatic Fallback**

    Uses Google News RSS if GDELT is unavailable.

    **3. Company Identification**

    Matches selected company names and known aliases.

    **4. Sentiment Analysis**

    Uses the ProsusAI FinBERT transformer model
    to classify financial news into positive,
    negative, and neutral sentiment.

    **5. Market Interpretation**

    Generates rule-based explanations of
    possible market implications.

    **6. Results**

    Displays sentiment metrics, charts,
    article-level analysis, and downloadable CSV reports.
    """)

    st.warning(
        "The first analysis downloads the FinBERT model "
        "and may take a few minutes. News provider availability "
        "is not guaranteed. Always verify the original articles."
    )

    st.caption(
        "MarketPulse AI — NLP Hackathon Project"
    )
