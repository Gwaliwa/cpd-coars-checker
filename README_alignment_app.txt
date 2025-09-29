
CPD ↔ COAR Alignment Checker — Streamlit App
============================================

1) Create & activate a virtual environment (recommended)
   python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)

2) Install deps
   pip install -r requirements.txt

3) Run locally
   streamlit run app_alignment_streamlit.py --server.port 8502

4) In the app
   - Upload your CPD CSV and COAR CSV
   - Map columns (country, region, year, full_text) to your headers
   - Choose mode: latest (most recent COAR per country) or aggregate (average 2020–2024)
   - (Optional) Edit topic seeds and related pairs in JSON
   - Click "Run alignment"
   - Review tables and download CSV outputs

Notes
-----
- If your CSVs already have topic_* probability columns (topic_Inclusion, topic_SEL, ...),
  the app uses them. Otherwise it computes scores from the regex seeds.
- You can customize the regex seeds and related pairs to match your ToR or portfolio language.
- No external services; everything runs locally.
