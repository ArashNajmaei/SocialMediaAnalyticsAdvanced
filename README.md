# Social Text Intelligence Lab — BERTopic Edition

A Streamlit app for social-media and review text analytics.

## Topic modelling methods
- **BERTopic** — semantic sentence embeddings (`all-MiniLM-L6-v2`) + UMAP + HDBSCAN + c-TF-IDF.
- **NMF** — TF-IDF matrix factorisation baseline.
- **LDA** — probabilistic bag-of-words baseline.
- **Compare Models** — runs all three and displays topic prevalence and leading-term comparisons; BERTopic powers the detailed interactive exploration.

## Other analytics
- CSV upload / URL loading
- automatic text-column suggestion
- VADER sentiment inferred from text
- unigrams, bigrams, trigrams and word clouds
- topic prevalence and representative documents
- topic × sentiment × theoretical-lens relevance
- document-topic map
- Brand Personalisation, Value Co-Creation, Brand Salience and Custom Lens
- downloadable analysed and topic-assigned data

## Deploy on Streamlit Community Cloud
1. Upload every file in this folder directly to the **root** of your GitHub repository.
2. In Streamlit Community Cloud choose `app.py` as the Main file path.
3. Deploy/reboot the app.
4. On the first BERTopic run, the sentence-transformer model will be downloaded. This can take a few minutes.

## Recommended test
Upload `mock_social_media_text_data_no_sentiment.csv` and choose:
- Text column: `text`
- Date column: `date`
- Grouping: `platform` or `brand`
- Topic method: `BERTopic`

The uploaded data does **not** need a sentiment column; sentiment is inferred by the app.

## BERTopic outliers
HDBSCAN may classify some documents as topic `-1`. The app deliberately shows these as **Topic 0 — Outliers / unclustered** rather than silently dropping them.

## Deployment note
BERTopic is substantially heavier than NMF/LDA. This package pins Python 3.11 for broader compatibility with UMAP/HDBSCAN/transformer dependencies. If Streamlit Community Cloud reaches resource limits on a very large corpus, sample the corpus for exploratory runs or use a larger hosted environment.

## V4 additions: stop words and topic regression

### Stop-word controls
The sidebar now lets analysts:
- remove standard English stop words;
- preserve negations such as `no`, `not`, and `never` (recommended);
- add corpus-specific stop words such as brand names, platform names, or generic product terms.

For BERTopic, full sentences are retained for transformer embeddings and stop-word removal is applied to the CountVectorizer/c-TF-IDF topic representation. For NMF/LDA and text-mining outputs, the active stop-word list is applied to the modelling vocabulary. Sentiment is always calculated from the original unstripped text.

### Topic Regression tab
After fitting a topic model, open **Topic Regression**. The app supports:
1. **Fractional logit** for a 0–1 topic weight/proportion outcome.
2. **OLS with HC3 robust standard errors** as a transparent sensitivity model.
3. **Dominant-topic logistic regression** for whether a document's dominant topic equals the selected topic.
4. **Outcome regression using topic weights as predictors**, using OLS for numeric outcomes and logistic regression for binary outcomes.

Regression output includes coefficients, robust standard errors, p-values, 95% confidence intervals, a coefficient plot, and downloadable results.

### STM note
This Python app does not fit an R Structural Topic Model (STM). STM is recommended when document-level covariates are meant to enter the topic model itself and the primary inferential question concerns covariate effects on topic prevalence or topic content. Post-hoc regression on NMF/LDA/BERTopic outputs is useful for exploratory/robustness analysis but does not automatically propagate uncertainty from topic estimation into the regression.

## V5 Regression Studio

Regression Studio now lets analysts select dependent and independent variables by family:
- Topic outputs: continuous topic weights and dominant-topic binary indicators.
- Text-derived variables: sentiment score, theoretical-lens relevance, word count, and character count.
- Original metadata: numeric and categorical fields from the uploaded CSV.

The app automatically recommends fractional logit for topic weights, binary logistic regression for binary outcomes, and OLS with HC3 robust standard errors for continuous numeric outcomes. Topic-to-topic models display a compositional-data warning.

## STM

The Python Streamlit app does not claim to estimate the R `stm` model natively. The Regression Studio includes an STM-ready CSV export and a generated `run_stm.R` template so the same corpus and metadata can be analysed using the canonical R STM package when structural topic modelling is required.
