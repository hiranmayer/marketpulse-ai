# MarketPulse AI — 25-minute hackathon starter

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
pip install -r requirements.txt
streamlit run app.py
```

The app fetches real article headlines from GDELT DOC 2.1 and runs ProsusAI/finbert sentiment classification.

## Deploy on Streamlit Community Cloud
1. Push `app.py` and `requirements.txt` to a public GitHub repository.
2. Sign in at https://share.streamlit.io/
3. Click **Create app**, select the repository, branch, and `app.py`.
4. Deploy. The first model load may take time and free resources may be limited.

## Important limitations
- Entity matching is query-based, not robust ticker/company entity linking.
- Sentiment is based on headlines, not full article context.
- Market implications are cautious rule-based descriptions, not forecasts or investment advice.
- GDELT results depend on its indexed coverage and can include irrelevant mentions.
