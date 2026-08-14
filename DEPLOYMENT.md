# Deployment checklist

1. Extract the ZIP.
2. Upload the *contents* of the extracted folder to the root of the GitHub repository.
3. Confirm `app.py`, `requirements.txt`, and `runtime.txt` are all visible at repository root.
4. In Streamlit Community Cloud, set Main file path to `app.py`.
5. Reboot/redeploy after replacing an older version.
6. Wait for BERTopic, sentence-transformers, UMAP and HDBSCAN dependencies to install.
7. The first BERTopic analysis downloads `all-MiniLM-L6-v2`; subsequent cached use is faster while the runtime remains warm.

## V4
`statsmodels` is included in `requirements.txt` for the Topic Regression workspace. No separate installation is required on Streamlit Cloud.
