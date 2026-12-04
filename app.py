import streamlit as st
import requests
import pandas as pd
from transformers import pipeline
from urllib.parse import quote
import re
from datetime import datetime

st.set_page_config(page_title="MarketPulse AI", page_icon="📈", layout="wide")
st.title("📈 MarketPulse AI")
st.caption("Financial News → Company Identification → FinBERT Sentiment → Market Implications")
st.info("Uses live headlines from GDELT and FinBERT sentiment. Educational research tool only — not investment advice.")

@st.cache_resource(show_spinner="Loading FinBERT model (first run can take a few minutes)...")
def load_model():
    return pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        top_k=None
    )

@st.cache_data(ttl=600, show_spinner=False)

def fetch_news(company, max_records=15):
    # Fetch real financial news from GDELT
    params = {
        "query": f'"{company}"',
        "mode": "ArtList",
        "format": "json",
        "maxrecords": max_records,
        "sort": "DateDesc",
        "timespan": "7d"
    }

    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    response = requests.get(url, params=params, timeout=25)
    response.raise_for_status()

    data = response.json()
    articles = data.get("articles", [])

    cleaned = []
    seen = set()

    # Get company name and its known aliases
    aliases = COMPANIES.get(company, [company])
    aliases = [alias.lower() for alias in aliases]

    for item in articles:
        title = (item.get("title") or "").strip()
        link = item.get("url", "")

        # Filter headlines that do not mention the company
        if not any(alias in title.lower() for alias in aliases):
            continue

        # Remove duplicate headlines
        if title and title.lower() not in seen:
            seen.add(title.lower())

            cleaned.append({
                "title": title,
                "source": item.get("domain", "Unknown"),
                "published": item.get("seendate", ""),
                "url": link
            })

    return cleaned


def implication(label):
    if label == "positive":
        return "Potentially supportive signal: the headline tone may reflect optimism, favourable results, growth, or improving expectations. Verify against the full article and company fundamentals."
    if label == "negative":
        return "Potential risk signal: the headline tone may reflect losses, regulatory pressure, weak outlook, litigation, or operational concerns. Verify the event's materiality and whether it is already priced in."
    return "Mixed or unclear signal: the headline may be factual, balanced, or lack enough context to infer direction. Read the full article before drawing conclusions."

# Small explicit company directory for entity linking.
# The app searches only companies entered/selected by the user; it does not invent company mentions.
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

with st.sidebar:
    st.header("Analysis settings")
    selected = st.selectbox("Choose a company", list(COMPANIES.keys()))
    custom = st.text_input("Or enter another company name", placeholder="e.g. HDFC Bank")
    company = custom.strip() or selected
    count = st.slider("Maximum headlines", 5, 25, 15)
    run = st.button("Fetch news & analyse", type="primary", use_container_width=True)

if run:
    try:
        headlines = fetch_news(company, count)
        if not headlines:
            st.warning("No recent headlines found. Try another company name.")
            st.stop()

        st.success(f"Retrieved {len(headlines)} real news headlines mentioning **{company}**.")
        model = load_model()
        texts = [x["title"][:512] for x in headlines]
        predictions = model(texts)

        rows = []
        for article, scores in zip(headlines, predictions):
            best = max(scores, key=lambda x: x["score"])
            sentiment = best["label"].lower()
            rows.append({
                **article,
                "sentiment": sentiment,
                "confidence": round(float(best["score"]), 3),
                "implication": implication(sentiment)
            })

        df = pd.DataFrame(rows)
        counts = df["sentiment"].value_counts()
        a, b, c = st.columns(3)
        a.metric("Positive headlines", int(counts.get("positive", 0)))
        b.metric("Neutral headlines", int(counts.get("neutral", 0)))
        c.metric("Negative headlines", int(counts.get("negative", 0)))

        st.subheader(f"Sentiment overview: {company}")
        st.bar_chart(counts)
        st.subheader("Headline-level analysis")
        for row in rows:
            with st.expander(f"{row['sentiment'].upper()} · {row['title']}"):
                st.write(f"**Source:** {row['source']}")
                st.write(f"**Published:** {row['published']}")
                st.write(f"**FinBERT confidence:** {row['confidence']:.1%}")
                st.write(f"**Possible market implication:** {row['implication']}")
                if row["url"]:
                    st.markdown(f"[Read original article]({row['url']})")

        st.download_button(
            "Download analysis as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"{re.sub(r'[^a-zA-Z0-9]+','_',company)}_sentiment.csv",
            mime="text/csv"
        )
        st.caption("Entity linking in this prototype is query-based: the selected company name is used to retrieve matching articles. It is not full ticker-level disambiguation.")
    except requests.RequestException as e:
        st.error(f"News retrieval failed: {e}. Try again or choose another company.")
    except Exception as e:
        st.error(f"Analysis error: {e}")

else:
    st.markdown("### How it works")
    st.markdown("""
    1. **News collection:** retrieves actual recent article headlines from GDELT.
    2. **Company identification:** uses the company selected/entered as the entity query.
    3. **Sentiment analysis:** classifies each headline with the ProsusAI FinBERT model.
    4. **Market interpretation:** generates cautious, rule-based explanations from the sentiment label.
    5. **Output:** dashboard, article links, and downloadable CSV.
    """)
    st.warning("The first analysis downloads the FinBERT model and may take a few minutes. Headlines alone can omit context; this tool does not predict stock prices.")
