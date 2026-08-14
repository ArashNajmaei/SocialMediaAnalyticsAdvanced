import io
import re
import html
from collections import Counter
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import LatentDirichletAllocation, NMF, PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import statsmodels.api as sm

st.set_page_config(page_title="Social Text Intelligence Lab", page_icon="🧠", layout="wide")

# -----------------------------
# Styling
# -----------------------------
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
      [data-testid="stMetricValue"] {font-size: 1.65rem;}
      .hero {
        padding: 1.15rem 1.35rem; border: 1px solid rgba(128,128,128,.20);
        border-radius: 18px; margin-bottom: .8rem;
        background: linear-gradient(120deg, rgba(79,70,229,.10), rgba(14,165,233,.06));
      }
      .small-note {opacity:.74; font-size:.9rem;}
      .topic-card {padding:.8rem 1rem;border:1px solid rgba(128,128,128,.2);border-radius:14px;margin:.35rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class='hero'>
      <h1 style='margin:0'>🧠 Social Text Intelligence Lab</h1>
      <p style='margin:.35rem 0 0 0'>Interactive topic modelling, sentiment analysis and text mining for social-media and review data.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Subject lenses
# -----------------------------
SUBJECT_LENSES = {
    "Brand Personalisation": {
        "description": "How customers discuss tailoring, relevance, individual treatment, recommendations and customised experiences.",
        "keywords": [
            "personalized", "personalised", "personalization", "personalisation", "personal", "customized",
            "customised", "customization", "customisation", "tailored", "tailor", "recommendation",
            "recommended", "relevant", "preference", "preferences", "individual", "individualized",
            "individualised", "for me", "my needs", "my taste", "profile", "targeted", "unique experience",
            "recognize me", "recognise me", "suggested", "algorithm", "recommendations"
        ],
    },
    "Value Co-Creation": {
        "description": "How customers participate in creating value through interaction, feedback, collaboration and shared experience.",
        "keywords": [
            "co-create", "co creation", "cocreation", "collaborate", "collaboration", "participate", "participation",
            "community", "feedback", "contribute", "contribution", "together", "interaction", "engage", "engagement",
            "involve", "involvement", "customer input", "user input", "suggestion", "ideas", "shared value",
            "experience", "relationship", "dialogue", "conversation", "help improve", "build together"
        ],
    },
    "Brand Salience": {
        "description": "How strongly and readily a brand is noticed, recalled, recognised and mentally available in relevant situations.",
        "keywords": [
            "remember", "recall", "recognize", "recognise", "recognition", "awareness", "aware", "notice", "noticed",
            "top of mind", "first brand", "think of", "familiar", "familiarity", "memorable", "iconic", "visible",
            "visibility", "brand name", "logo", "distinctive", "stand out", "stands out", "mental availability",
            "comes to mind", "heard of", "known brand"
        ],
    },
    "Custom Lens": {
        "description": "Create your own construct dictionary for exploratory theory-driven analysis.",
        "keywords": [],
    },
}

# -----------------------------
# Utilities
# -----------------------------
@st.cache_data(show_spinner=False)
def load_csv_bytes(raw: bytes) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except Exception as e:
            last_err = e
    raise last_err

@st.cache_data(show_spinner=False)
def load_csv_url(url: str) -> pd.DataFrame:
    return pd.read_csv(url)

def likely_text_columns(df: pd.DataFrame):
    candidates = []
    preferred = ["text", "comment", "comments", "review", "content", "body", "message", "caption", "title", "post"]
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            sample = df[col].dropna().astype(str).head(500)
            avg_len = sample.str.len().mean() if len(sample) else 0
            score = avg_len
            if str(col).lower().strip() in preferred:
                score += 1000
            if any(k in str(col).lower() for k in preferred):
                score += 300
            candidates.append((col, score))
    return [c for c, _ in sorted(candidates, key=lambda x: x[1], reverse=True)]

def clean_text(text: str, keep_hashtags=True) -> str:
    text = html.unescape(str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    if keep_hashtags:
        text = re.sub(r"#(\w+)", r" \1 ", text)
    else:
        text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^\w\s'’-]", " ", text, flags=re.UNICODE)
    text = re.sub(r"[_\d]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

def build_stopword_list(use_english=True, custom_words=None, preserve_negations=True):
    words = set(ENGLISH_STOP_WORDS) if use_english else set()
    if preserve_negations:
        words -= {"no", "not", "nor", "never", "none", "cannot"}
    if custom_words:
        words.update(w.strip().lower() for w in custom_words if w and w.strip())
    return tuple(sorted(words))

def remove_stopwords_from_text(text, stop_words):
    stop = set(stop_words or [])
    return " ".join(tok for tok in str(text).split() if tok.lower() not in stop)

def sentiment_label(score):
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"

@st.cache_data(show_spinner=False)
def add_sentiment(df: pd.DataFrame, text_col: str):
    analyzer = SentimentIntensityAnalyzer()
    out = df.copy()
    scores = out[text_col].fillna("").astype(str).apply(analyzer.polarity_scores)
    out["sentiment_compound"] = scores.apply(lambda x: x["compound"])
    out["sentiment_positive"] = scores.apply(lambda x: x["pos"])
    out["sentiment_neutral"] = scores.apply(lambda x: x["neu"])
    out["sentiment_negative"] = scores.apply(lambda x: x["neg"])
    out["sentiment_label"] = out["sentiment_compound"].apply(sentiment_label)
    return out

def extract_ngrams(texts, ngram_range=(1, 1), top_n=25, min_df=2, max_df=0.95, stop_words=None):
    try:
        vec = CountVectorizer(stop_words=list(stop_words) if stop_words else None, ngram_range=ngram_range, min_df=min_df, max_df=max_df)
        X = vec.fit_transform(texts)
        counts = np.asarray(X.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        idx = counts.argsort()[::-1][:top_n]
        return pd.DataFrame({"term": terms[idx], "frequency": counts[idx]})
    except ValueError:
        return pd.DataFrame(columns=["term", "frequency"])

def topic_terms(model, feature_names, n_top_words=10):
    records = []
    for topic_idx, topic in enumerate(model.components_):
        top_ids = topic.argsort()[::-1][:n_top_words]
        for rank, idx in enumerate(top_ids, 1):
            records.append({"topic": topic_idx + 1, "rank": rank, "term": feature_names[idx], "weight": float(topic[idx])})
    return pd.DataFrame(records)

@st.cache_data(show_spinner=False)
def run_sklearn_topics(texts, method, n_topics, n_words, min_df, max_df, max_features, stop_words=None):
    texts = pd.Series(texts).fillna("").astype(str).tolist()
    if method == "LDA":
        vectorizer = CountVectorizer(stop_words=list(stop_words) if stop_words else None, min_df=min_df, max_df=max_df, max_features=max_features, ngram_range=(1, 2))
        X = vectorizer.fit_transform(texts)
        model = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method="batch", max_iter=20)
        doc_topic = model.fit_transform(X)
    else:
        vectorizer = TfidfVectorizer(stop_words=list(stop_words) if stop_words else None, min_df=min_df, max_df=max_df, max_features=max_features, ngram_range=(1, 2), sublinear_tf=True)
        X = vectorizer.fit_transform(texts)
        model = NMF(n_components=n_topics, init="nndsvda", random_state=42, max_iter=400)
        doc_topic = model.fit_transform(X)
    terms = topic_terms(model, vectorizer.get_feature_names_out(), n_words)
    dominant = doc_topic.argmax(axis=1) + 1
    strength = doc_topic.max(axis=1)
    return terms, doc_topic, dominant, strength

@st.cache_resource(show_spinner=False)
def load_bertopic_embedding_model():
    # Lazy import keeps NMF/LDA usable even if BERTopic is unavailable.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data(show_spinner=False)
def run_bertopic_topics(texts, target_topics, n_words, stop_words=None):
    """Run BERTopic with semantic embeddings, UMAP/HDBSCAN clustering and c-TF-IDF.

    BERTopic may produce topic -1 for outliers. In the UI this is mapped to topic 0
    so analysts can inspect rather than silently discard those documents.
    """
    from bertopic import BERTopic
    from umap import UMAP
    from hdbscan import HDBSCAN

    docs = pd.Series(texts).fillna("").astype(str).tolist()
    if len(docs) < 10:
        raise ValueError("BERTopic needs at least about 10 documents; 50+ is recommended.")

    embedding_model = load_bertopic_embedding_model()
    embeddings = embedding_model.encode(docs, show_progress_bar=False, normalize_embeddings=True)

    # Conservative settings for social-media corpora and Streamlit deployment.
    min_cluster_size = max(5, min(15, len(docs) // 30))
    n_neighbors = max(5, min(15, len(docs) - 1))
    umap_model = UMAP(
        n_neighbors=n_neighbors, n_components=5, min_dist=0.0,
        metric="cosine", random_state=42
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size, metric="euclidean",
        cluster_selection_method="eom", prediction_data=True
    )

    # Keep full sentences for transformer embeddings; remove stop words only from
    # c-TF-IDF topic representations, as recommended by BERTopic.
    vectorizer_model = CountVectorizer(
        stop_words=list(stop_words) if stop_words else None,
        ngram_range=(1, 2),
        min_df=2 if len(docs) >= 50 else 1,
    )

    model = BERTopic(
        embedding_model=embedding_model,
        vectorizer_model=vectorizer_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        nr_topics=int(target_topics),
        top_n_words=int(n_words),
        calculate_probabilities=True,
        verbose=False,
    )
    raw_topics, probs = model.fit_transform(docs, embeddings)

    # UI topic IDs: outlier -1 -> 0; BERTopic 0 -> 1, 1 -> 2, ...
    dominant = np.array([0 if int(t) == -1 else int(t) + 1 for t in raw_topics], dtype=int)

    records = []
    for raw_topic in sorted(set(raw_topics)):
        if int(raw_topic) == -1:
            continue
        words = model.get_topic(int(raw_topic)) or []
        for rank, (term, weight) in enumerate(words[:n_words], 1):
            records.append({
                "topic": int(raw_topic) + 1, "rank": rank,
                "term": str(term), "weight": float(weight)
            })
    terms = pd.DataFrame(records, columns=["topic", "rank", "term", "weight"])

    # A dense topic-membership matrix is useful for the app's PCA map.
    # BERTopic probability columns represent non-outlier topics.
    if probs is not None and np.ndim(probs) == 2:
        doc_topic = np.asarray(probs, dtype=float)
        strength = np.max(doc_topic, axis=1)
        # Outliers can have low probabilities; preserve their actual assignment.
    else:
        unique_non_outliers = sorted(t for t in set(raw_topics) if int(t) != -1)
        k = max(1, len(unique_non_outliers))
        lookup = {int(t): i for i, t in enumerate(unique_non_outliers)}
        doc_topic = np.zeros((len(docs), k), dtype=float)
        for i, t in enumerate(raw_topics):
            if int(t) in lookup:
                doc_topic[i, lookup[int(t)]] = 1.0
        strength = doc_topic.max(axis=1)

    info = model.get_topic_info()
    return terms, doc_topic, dominant, strength, info

def subject_relevance(texts, keywords):
    if not keywords:
        return np.zeros(len(texts)), np.zeros(len(texts), dtype=int)
    docs = pd.Series(texts).fillna("").astype(str).str.lower().tolist()
    keyword_doc = " ".join(keywords)
    corpus = docs + [keyword_doc]
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        X = vec.fit_transform(corpus)
        semantic = cosine_similarity(X[:-1], X[-1]).ravel()
    except Exception:
        semantic = np.zeros(len(docs))
    pattern = re.compile("|".join(re.escape(k.lower()) for k in sorted(keywords, key=len, reverse=True)), flags=re.I)
    counts = np.array([len(pattern.findall(t)) for t in docs])
    if semantic.max() > 0:
        semantic = semantic / semantic.max()
    lexical = np.log1p(counts)
    if lexical.max() > 0:
        lexical = lexical / lexical.max()
    score = 100 * (0.65 * semantic + 0.35 * lexical)
    return np.round(score, 1), counts

def make_download(df):
    return df.to_csv(index=False).encode("utf-8")

# -----------------------------
# Sidebar: data and settings
# -----------------------------
with st.sidebar:
    st.header("1 · Data")
    source_mode = st.radio("Load CSV from", ["Upload file", "CSV URL"], horizontal=True)
    df = None
    data_name = None
    try:
        if source_mode == "Upload file":
            uploaded = st.file_uploader("Choose a CSV file", type=["csv"], help="Upload scraped/exported social-media, review or forum text data.")
            if uploaded is not None:
                df = load_csv_bytes(uploaded.getvalue())
                data_name = uploaded.name
        else:
            url = st.text_input("Public CSV URL", placeholder="https://.../data.csv")
            if url:
                parsed = urlparse(url)
                if parsed.scheme in ("http", "https"):
                    df = load_csv_url(url)
                    data_name = url.split("/")[-1] or "remote.csv"
                else:
                    st.warning("Please use an http(s) CSV URL.")
    except Exception as e:
        st.error(f"Could not load CSV: {e}")

    st.header("2 · Research lens")
    lens_name = st.radio("Subject area", list(SUBJECT_LENSES.keys()))
    lens = SUBJECT_LENSES[lens_name].copy()
    if lens_name == "Custom Lens":
        custom_name = st.text_input("Custom construct name", value="Custom construct")
        custom_kw = st.text_area("Keywords / phrases (comma-separated)", placeholder="keyword, phrase, another term")
        lens["description"] = f"Custom construct: {custom_name}"
        lens["keywords"] = [x.strip() for x in custom_kw.split(",") if x.strip()]
    st.caption(lens["description"])

if df is None:
    st.info("Upload a CSV (or provide a public CSV URL) to begin. Your file should contain at least one column with social-media posts, comments, captions or reviews.")
    st.markdown("**Good input examples:** YouTube comments, Reddit posts/comments, App Store/Google Play reviews, Trustpilot reviews, X/Twitter exports, Instagram captions/comments, Facebook comments, survey verbatims or customer-support text.")
    st.stop()

if df.empty:
    st.error("The CSV is empty.")
    st.stop()

text_candidates = likely_text_columns(df)
if not text_candidates:
    st.error("No text-like columns were detected in the CSV.")
    st.stop()

with st.sidebar:
    st.header("3 · Analysis setup")
    text_col = st.selectbox("Text column", df.columns.tolist(), index=df.columns.get_loc(text_candidates[0]) if text_candidates[0] in df.columns else 0)
    group_candidates = ["None"] + [c for c in df.columns if c != text_col]
    default_group_idx = 0
    for i, c in enumerate(group_candidates):
        if str(c).lower() in {"platform", "source", "channel", "brand", "product", "app"}:
            default_group_idx = i; break
    group_col = st.selectbox("Optional grouping column", group_candidates, index=default_group_idx)
    keep_hashtags = st.checkbox("Keep hashtag words", value=True)
    st.markdown("**Stop-word controls**")
    remove_english_stop = st.checkbox("Remove standard English stop words", value=True,
        help="Applied to text-mining and topic representations. Sentiment is always computed from the original text.")
    preserve_negations = st.checkbox("Preserve negations (no/not/never)", value=True,
        help="Recommended because negation can change meaning and sentiment.")
    custom_stop_text = st.text_area("Additional stop words (comma-separated)",
        placeholder="brandname, app, product, company",
        help="Useful for corpus-specific high-frequency words that add little topical meaning.")
    custom_stop_words = [x.strip() for x in custom_stop_text.split(",") if x.strip()]
    active_stop_words = build_stopword_list(remove_english_stop, custom_stop_words, preserve_negations)

# Base processing
work = df.copy()
work[text_col] = work[text_col].fillna("").astype(str)
work = work[work[text_col].str.strip().ne("")].copy()
work["clean_text"] = work[text_col].apply(lambda x: clean_text(x, keep_hashtags=keep_hashtags))
work["modeling_text"] = work["clean_text"].apply(lambda x: remove_stopwords_from_text(x, active_stop_words))
work["word_count"] = work["clean_text"].str.split().str.len()
work["character_count"] = work[text_col].str.len()
work = add_sentiment(work, text_col)
rel_score, rel_hits = subject_relevance(work["clean_text"], lens["keywords"])
work["subject_relevance"] = rel_score
work["subject_keyword_hits"] = rel_hits

# Filters
with st.sidebar:
    st.header("4 · Filters")
    min_words = int(work["word_count"].min()) if len(work) else 0
    max_words = int(work["word_count"].max()) if len(work) else 1
    if max_words > min_words:
        word_range = st.slider("Word count", min_words, max_words, (min_words, max_words))
    else:
        word_range = (min_words, max_words)
    sentiments = st.multiselect("Sentiment", ["Positive", "Neutral", "Negative"], default=["Positive", "Neutral", "Negative"])
    relevance_min = st.slider("Minimum subject relevance", 0, 100, 0, help="Theory-guided relevance score based on the selected construct dictionary.")

filtered = work[
    work["word_count"].between(word_range[0], word_range[1])
    & work["sentiment_label"].isin(sentiments)
    & (work["subject_relevance"] >= relevance_min)
].copy()

if filtered.empty:
    st.warning("No rows remain after filtering. Adjust the filters in the sidebar.")
    st.stop()

# -----------------------------
# KPI strip
# -----------------------------
cols = st.columns(6)
cols[0].metric("Texts", f"{len(filtered):,}")
cols[1].metric("Avg words", f"{filtered['word_count'].mean():.1f}")
cols[2].metric("Positive", f"{(filtered['sentiment_label']=='Positive').mean():.0%}")
cols[3].metric("Negative", f"{(filtered['sentiment_label']=='Negative').mean():.0%}")
cols[4].metric("Avg sentiment", f"{filtered['sentiment_compound'].mean():.2f}")
cols[5].metric(f"{lens_name} ≥50", f"{(filtered['subject_relevance']>=50).mean():.0%}")

st.caption(f"Dataset: **{data_name}** · Analysing **{text_col}** · Lens: **{lens_name}** · {len(filtered):,} of {len(work):,} usable texts currently shown")

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Overview", "⛏️ Text Mining", "🙂 Sentiment", "🧩 Topic Modelling", "📈 Topic Regression", "🎯 Subject Lens", "🔎 Data Explorer"
])

with tab1:
    c1, c2 = st.columns([1, 1])
    with c1:
        sent_counts = filtered["sentiment_label"].value_counts().reindex(["Positive", "Neutral", "Negative"]).fillna(0).reset_index()
        sent_counts.columns = ["Sentiment", "Count"]
        fig = px.bar(sent_counts, x="Sentiment", y="Count", title="Sentiment distribution", text_auto=True)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(filtered, x="word_count", nbins=30, title="Text length distribution", labels={"word_count":"Words per text"})
        st.plotly_chart(fig, use_container_width=True)

    if group_col != "None":
        g = filtered[group_col].fillna("Missing").astype(str)
        top_groups = g.value_counts().head(20).index
        tmp = filtered[g.isin(top_groups)].copy()
        tmp[group_col] = tmp[group_col].fillna("Missing").astype(str)
        summary = tmp.groupby(group_col).agg(
            texts=(text_col, "size"), avg_sentiment=("sentiment_compound", "mean"), avg_relevance=("subject_relevance", "mean")
        ).reset_index().sort_values("texts", ascending=False)
        fig = px.scatter(summary, x="avg_sentiment", y="avg_relevance", size="texts", hover_name=group_col,
                         title=f"Groups: sentiment × {lens_name} relevance", labels={"avg_sentiment":"Average sentiment", "avg_relevance":"Average relevance"})
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Term and phrase mining")
    c1, c2, c3 = st.columns(3)
    ngram_n = c1.selectbox("Phrase length", [1, 2, 3], format_func=lambda x: {1:"Unigrams",2:"Bigrams",3:"Trigrams"}[x])
    top_n = c2.slider("Top terms", 10, 60, 25)
    min_df_tm = c3.slider("Minimum document frequency", 1, min(20, max(1, len(filtered)//10)), 2 if len(filtered) >= 20 else 1)
    terms = extract_ngrams(filtered["modeling_text"], (ngram_n, ngram_n), top_n=top_n, min_df=min_df_tm, stop_words=active_stop_words)
    c1, c2 = st.columns([1.15, .85])
    with c1:
        if len(terms):
            fig = px.bar(terms.sort_values("frequency"), x="frequency", y="term", orientation="h", title="Most frequent terms / phrases")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough repeated terms for the current settings.")
    with c2:
        st.markdown("#### Word cloud")
        cloud_text = " ".join(filtered["clean_text"].tolist())
        if cloud_text.strip():
            wc = WordCloud(width=1000, height=650, background_color="white", stopwords=set(), collocations=False, max_words=150).generate(cloud_text)
            fig_wc, ax = plt.subplots(figsize=(9, 5.8))
            ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
            st.pyplot(fig_wc, use_container_width=True)
            plt.close(fig_wc)

    st.markdown("#### Terms associated with positive vs negative texts")
    pos_terms = extract_ngrams(filtered.loc[filtered.sentiment_label=="Positive", "modeling_text"], (1,2), 15, 1, stop_words=active_stop_words)
    neg_terms = extract_ngrams(filtered.loc[filtered.sentiment_label=="Negative", "modeling_text"], (1,2), 15, 1, stop_words=active_stop_words)
    a,b = st.columns(2)
    a.dataframe(pos_terms, use_container_width=True, hide_index=True)
    b.dataframe(neg_terms, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Sentiment intelligence")
    c1,c2 = st.columns(2)
    with c1:
        fig = px.histogram(filtered, x="sentiment_compound", nbins=40, title="VADER compound sentiment", labels={"sentiment_compound":"Compound score (−1 to +1)"})
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(filtered, x="sentiment_label", y="sentiment_compound", points="outliers", title="Sentiment score by class")
        st.plotly_chart(fig, use_container_width=True)

    if group_col != "None":
        agg = filtered.groupby(group_col).agg(texts=(text_col,"size"), sentiment=("sentiment_compound","mean")).reset_index()
        agg = agg[agg.texts >= max(1, int(np.percentile(agg.texts, 25)))].sort_values("sentiment")
        fig = px.bar(agg.tail(25), x="sentiment", y=group_col, orientation="h", title=f"Average sentiment by {group_col}")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Most positive and most negative texts")
    c1,c2 = st.columns(2)
    show_cols = [text_col, "sentiment_compound", "subject_relevance"]
    c1.dataframe(filtered.nlargest(10, "sentiment_compound")[show_cols], hide_index=True, use_container_width=True)
    c2.dataframe(filtered.nsmallest(10, "sentiment_compound")[show_cols], hide_index=True, use_container_width=True)

with tab4:
    st.subheader("Unsupervised topic discovery")
    st.caption("BERTopic uses semantic sentence embeddings + UMAP/HDBSCAN + c-TF-IDF; NMF and LDA provide classical benchmark models.")
    c1,c2,c3,c4 = st.columns(4)
    method = c1.radio("Model", ["BERTopic", "NMF", "LDA", "Compare Models"], horizontal=True)
    upper_topics = min(20, max(2, len(filtered)//5))
    n_topics = c2.slider("Number of topics", 2, upper_topics, min(6, upper_topics))
    n_words = c3.slider("Words per topic", 5, 20, 10)
    max_features = c4.selectbox("Vocabulary cap", [2000, 5000, 10000, 20000], index=1)
    min_df_topic = 2 if len(filtered) >= 30 else 1

    if len(filtered) < max(10, n_topics*2):
        st.warning("Topic models are more stable with more documents. Consider using at least 20–50 texts for exploratory modelling and substantially more for research inference.")

    if st.button("Run topic model", type="primary", use_container_width=True):
        try:
            comparison_table = None
            if method == "BERTopic":
                with st.spinner("Running BERTopic: downloading/loading embeddings, then UMAP + HDBSCAN + c-TF-IDF… First run can take a few minutes."):
                    terms_df, doc_topic, dominant, strength, bt_info = run_bertopic_topics(
                        filtered["clean_text"], n_topics, n_words, active_stop_words
                    )
                detailed_method = "BERTopic"
            elif method == "Compare Models":
                with st.spinner("Running BERTopic, NMF and LDA for cross-model comparison…"):
                    bt_terms, bt_doc, bt_dom, bt_strength, bt_info = run_bertopic_topics(
                        filtered["clean_text"], n_topics, n_words, active_stop_words
                    )
                    nmf_terms, nmf_doc, nmf_dom, nmf_strength = run_sklearn_topics(
                        filtered["modeling_text"], "NMF", n_topics, n_words, min_df_topic, 0.95, max_features, active_stop_words
                    )
                    lda_terms, lda_doc, lda_dom, lda_strength = run_sklearn_topics(
                        filtered["modeling_text"], "LDA", n_topics, n_words, min_df_topic, 0.95, max_features, active_stop_words
                    )

                    rows = []
                    for model_name, tdf, dom in [
                        ("BERTopic", bt_terms, bt_dom), ("NMF", nmf_terms, nmf_dom), ("LDA", lda_terms, lda_dom)
                    ]:
                        prevalence = pd.Series(dom).value_counts(normalize=True).to_dict()
                        for tid, grp in tdf.groupby("topic"):
                            rows.append({
                                "model": model_name, "topic": int(tid),
                                "prevalence_pct": round(100 * prevalence.get(int(tid), 0), 1),
                                "top_terms": ", ".join(grp.sort_values("rank")["term"].head(8))
                            })
                    comparison_table = pd.DataFrame(rows)
                    terms_df, doc_topic, dominant, strength = bt_terms, bt_doc, bt_dom, bt_strength
                detailed_method = "BERTopic"
            else:
                with st.spinner("Fitting topic model…"):
                    terms_df, doc_topic, dominant, strength = run_sklearn_topics(
                        filtered["modeling_text"], method, n_topics, n_words, min_df_topic, 0.95, max_features, active_stop_words
                    )
                bt_info = None
                detailed_method = method
            st.session_state["topic_result"] = {
                "signature": (method, n_topics, n_words, len(filtered), lens_name),
                "method": detailed_method,
                "requested_method": method,
                "comparison_table": comparison_table,
                "terms": terms_df, "doc_topic": doc_topic, "dominant": dominant, "strength": strength,
                "bertopic_info": bt_info,
                "index": filtered.index.tolist(),
            }
        except ModuleNotFoundError as e:
            st.error(f"BERTopic dependency is missing: {e}. Deploy using the new GitHub package whose main requirements.txt includes BERTopic.")
        except Exception as e:
            st.error(f"Topic model could not be fitted: {e}")

    result = st.session_state.get("topic_result")
    if result:
        if result.get("comparison_table") is not None:
            st.markdown("#### Cross-model comparison")
            st.caption("The table compares topic prevalence and leading terms across BERTopic, NMF and LDA. BERTopic is used for the detailed interactive exploration below.")
            st.dataframe(result["comparison_table"], hide_index=True, use_container_width=True)
        topic_terms_df = result["terms"]
        dominant = result["dominant"]
        strength = result["strength"]
        doc_topic = result["doc_topic"]
        if len(dominant) == len(filtered):
            topic_data = filtered.copy()
            topic_data["topic"] = dominant
            topic_data["topic_strength"] = strength
            labels = topic_terms_df.groupby("topic")["term"].apply(lambda s: ", ".join(s.head(5))).to_dict() if not topic_terms_df.empty else {}
            if result.get("method") == "BERTopic":
                labels[0] = "Outliers / unclustered"
                outlier_n = int((topic_data["topic"] == 0).sum())
                st.info(f"BERTopic identified {topic_data['topic'].nunique() - (1 if outlier_n else 0)} substantive topics and {outlier_n} outlier/unclustered texts. Outliers are retained as Topic 0 for transparency.")
            topic_data["topic_label"] = topic_data["topic"].map(lambda x: f"T{x}: {labels.get(x,'')}")

            counts = topic_data["topic_label"].value_counts().reset_index()
            counts.columns = ["Topic", "Texts"]
            fig = px.bar(counts.sort_values("Texts"), x="Texts", y="Topic", orientation="h", title="Topic prevalence")
            st.plotly_chart(fig, use_container_width=True)

            selected_topic = st.selectbox("Explore a topic", sorted(topic_data["topic"].unique()), format_func=lambda x: f"Topic {x} — {labels.get(x,'')}")
            tt = topic_terms_df[topic_terms_df.topic == selected_topic].sort_values("weight")
            c1,c2 = st.columns([.8,1.2])
            with c1:
                if len(tt):
                    fig = px.bar(tt, x="weight", y="term", orientation="h", title=f"Topic {selected_topic} terms")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Topic 0 contains BERTopic outliers/unclustered texts, so it has no standard c-TF-IDF term representation.")
            with c2:
                st.markdown("#### Representative texts")
                rep = topic_data[topic_data.topic == selected_topic].nlargest(12, "topic_strength")[[text_col,"topic_strength","sentiment_compound","subject_relevance"]]
                st.dataframe(rep, hide_index=True, use_container_width=True)

            # Topic × sentiment and relevance
            agg = topic_data.groupby("topic_label").agg(texts=(text_col,"size"), sentiment=("sentiment_compound","mean"), relevance=("subject_relevance","mean")).reset_index()
            fig = px.scatter(agg, x="sentiment", y="relevance", size="texts", hover_name="topic_label", title=f"Topics: sentiment × {lens_name} relevance")
            st.plotly_chart(fig, use_container_width=True)

            # 2D document map from topic-membership matrix
            if doc_topic.shape[1] >= 2 and len(topic_data) >= 3:
                coords = PCA(n_components=2, random_state=42).fit_transform(normalize(doc_topic))
                map_df = pd.DataFrame({"x":coords[:,0], "y":coords[:,1], "Topic":topic_data["topic_label"].values,
                                       "Sentiment":topic_data["sentiment_label"].values,
                                       "Relevance":topic_data["subject_relevance"].values,
                                       "Text":topic_data[text_col].str.slice(0,180).values})
                fig = px.scatter(map_df, x="x", y="y", color="Topic", hover_data={"Text":True,"Sentiment":True,"Relevance":True,"x":False,"y":False},
                                 title="Interactive document-topic map (PCA of topic memberships)")
                st.plotly_chart(fig, use_container_width=True)

            export_topics = topic_data.copy()
            st.download_button("⬇️ Download topic-assigned data", make_download(export_topics), "topic_model_results.csv", "text/csv", use_container_width=True)
        else:
            st.info("Your filters changed since the topic model was run. Run the topic model again to refresh the results.")

with tab5:
    st.subheader("Regression Studio")
    st.caption("Select dependent and independent variables by family. Topic outputs, text-derived measures, and original metadata can be mixed in the same model.")
    result = st.session_state.get("topic_result")
    if not result or len(result.get("dominant", [])) != len(filtered):
        st.info("Run or refresh a topic model in the Topic Modelling tab first. Regression Studio uses the document-level topic outputs from that model.")
    else:
        reg_df = filtered.copy().reset_index(drop=True)
        doc_topic_reg = np.asarray(result["doc_topic"], dtype=float)
        dom_reg = np.asarray(result["dominant"], dtype=int)
        term_df_reg = result.get("terms", pd.DataFrame())

        topic_label_map = {}
        if isinstance(term_df_reg, pd.DataFrame) and not term_df_reg.empty:
            topic_label_map = term_df_reg.groupby("topic")["term"].apply(lambda x: ", ".join(x.head(4))).to_dict()

        topic_weight_cols = []
        for j in range(doc_topic_reg.shape[1]):
            col = f"topic_weight_{j+1}"
            reg_df[col] = doc_topic_reg[:, j]
            topic_weight_cols.append(col)

        reg_df["dominant_topic"] = dom_reg
        dominant_ids = sorted(set(dom_reg.tolist()))
        dominant_binary_cols = []
        for t in dominant_ids:
            col = f"dominant_topic_{t}"
            reg_df[col] = (dom_reg == t).astype(int)
            dominant_binary_cols.append(col)

        derived_candidates = [c for c in [
            "sentiment_compound", "subject_relevance", "word_count", "character_count"
        ] if c in reg_df.columns]

        generated_cols = set(topic_weight_cols + dominant_binary_cols + [
            "dominant_topic", "clean_text", "modeling_text", "sentiment_label",
            "subject_keyword_hits"
        ] + derived_candidates)
        metadata_candidates = [c for c in df.columns if c in reg_df.columns and c != text_col and c not in generated_cols]
        metadata_candidates = [c for c in metadata_candidates if reg_df[c].nunique(dropna=True) <= max(50, int(len(reg_df) * 0.5))]

        family_vars = {
            "Topic outputs": topic_weight_cols + dominant_binary_cols,
            "Text-derived variables": derived_candidates,
            "Original metadata": metadata_candidates,
        }

        def pretty_var(v):
            if v.startswith("topic_weight_"):
                t = int(v.rsplit("_", 1)[1])
                label = topic_label_map.get(t, "")
                return f"Topic {t} weight" + (f" — {label}" if label else "")
            if v.startswith("dominant_topic_"):
                t = int(v.rsplit("_", 1)[1])
                label = topic_label_map.get(t, "")
                return f"Dominant Topic {t} (yes/no)" + (f" — {label}" if label else "")
            friendly = {
                "sentiment_compound": "Sentiment score",
                "subject_relevance": f"{lens_name} relevance score",
                "word_count": "Word count",
                "character_count": "Character count",
            }
            return friendly.get(v, v)

        st.markdown("### 1 · Choose the dependent variable")
        dv_family = st.radio("Dependent-variable family", list(family_vars.keys()), horizontal=True, key="dv_family")
        dv_options = family_vars[dv_family]
        if dv_family == "Original metadata":
            dv_options = [c for c in dv_options if pd.api.types.is_numeric_dtype(reg_df[c]) or reg_df[c].nunique(dropna=True) == 2]
        if not dv_options:
            st.warning(f"No suitable variables from {dv_family} are available in the current data.")
            dv = None
        else:
            dv = st.selectbox("Dependent variable (DV)", dv_options, format_func=pretty_var, key="reg_dv")

        st.markdown("### 2 · Choose the independent variables")
        iv_families = st.multiselect(
            "Independent-variable families",
            list(family_vars.keys()),
            default=["Original metadata"] if family_vars["Original metadata"] else ["Topic outputs"],
            key="iv_families",
        )
        iv_candidates = []
        for fam in iv_families:
            iv_candidates.extend(family_vars[fam])
        iv_candidates = [c for c in dict.fromkeys(iv_candidates) if c != dv]
        ivs = st.multiselect("Independent variables (IVs)", iv_candidates, format_func=pretty_var, key="reg_ivs")

        model_kind = None
        if dv:
            yraw = reg_df[dv]
            if dv.startswith("topic_weight_"):
                model_kind = "Fractional logit"
                rationale = "The DV is a topic membership/proportion bounded between 0 and 1."
            elif yraw.nunique(dropna=True) == 2:
                model_kind = "Binary logistic regression"
                rationale = "The DV has two observed levels."
            elif pd.api.types.is_numeric_dtype(yraw):
                model_kind = "OLS with HC3 robust SE"
                rationale = "The DV is numeric and is not restricted to a binary outcome."
            else:
                model_kind = "Unsupported automatic model"
                rationale = "Choose a numeric or binary dependent variable in this version."
            st.info(f"**Recommended model: {model_kind}.** {rationale}")

        if dv and dv.startswith("topic_weight_") and any(v.startswith("topic_weight_") for v in ivs):
            st.warning("Topic proportions are compositional. Topic-to-topic coefficients can partly reflect the constrained topic-weight structure, so interpret them as associations and use sensitivity/STM analyses where appropriate.")

        st.markdown("### 3 · Estimate the model")
        if st.button("Run regression", type="primary", key="run_family_regression"):
            if not dv:
                st.warning("Choose a dependent variable.")
            elif not ivs:
                st.warning("Choose at least one independent variable.")
            elif model_kind == "Unsupported automatic model":
                st.error("This DV requires a model not yet implemented in the automatic interface.")
            else:
                try:
                    X_parts = []
                    for v in ivs:
                        if pd.api.types.is_numeric_dtype(reg_df[v]) or v.startswith("topic_weight_") or v.startswith("dominant_topic_"):
                            X_parts.append(pd.to_numeric(reg_df[v], errors="coerce").rename(v).to_frame())
                        else:
                            d = pd.get_dummies(reg_df[v].astype(str), prefix=v, drop_first=True, dtype=float)
                            if not d.empty:
                                X_parts.append(d)
                    if not X_parts:
                        st.error("No usable predictors remain after encoding.")
                    else:
                        X = pd.concat(X_parts, axis=1).replace([np.inf, -np.inf], np.nan)
                        y = reg_df[dv]
                        md = pd.concat([y.rename("y"), X], axis=1).dropna()
                        X2 = sm.add_constant(md.drop(columns="y"), has_constant="add")

                        if model_kind == "Binary logistic regression":
                            levels = list(pd.unique(md["y"]))
                            y2 = (md["y"] == levels[-1]).astype(float)
                            fit = sm.GLM(y2, X2, family=sm.families.Binomial()).fit(cov_type="HC3")
                            model_note = f"Binary logistic regression · event = {levels[-1]}"
                        elif model_kind == "Fractional logit":
                            y2 = pd.to_numeric(md["y"], errors="coerce").clip(0, 1)
                            fit = sm.GLM(y2, X2, family=sm.families.Binomial()).fit(cov_type="HC3")
                            model_note = "Fractional logit (Binomial GLM)"
                        else:
                            y2 = pd.to_numeric(md["y"], errors="coerce")
                            fit = sm.OLS(y2, X2).fit(cov_type="HC3")
                            model_note = "OLS with HC3 robust standard errors"

                        ci = fit.conf_int()
                        coef = pd.DataFrame({
                            "term": fit.params.index,
                            "estimate": fit.params.values,
                            "std_error": fit.bse.values,
                            "p_value": fit.pvalues.values,
                            "ci_low": ci.iloc[:, 0].values,
                            "ci_high": ci.iloc[:, 1].values,
                        })
                        st.success(f"{model_note} · N = {int(fit.nobs)}")
                        st.caption(f"DV: {pretty_var(dv)}")
                        st.dataframe(coef, hide_index=True, use_container_width=True)

                        plot_coef = coef[coef["term"] != "const"].copy()
                        if not plot_coef.empty:
                            fig = px.scatter(
                                plot_coef, x="estimate", y="term",
                                error_x=(plot_coef["ci_high"] - plot_coef["estimate"]),
                                error_x_minus=(plot_coef["estimate"] - plot_coef["ci_low"]),
                                title="Regression coefficients with 95% confidence intervals",
                            )
                            fig.add_vline(x=0, line_dash="dash")
                            st.plotly_chart(fig, use_container_width=True)
                        st.download_button("⬇️ Download regression coefficients", make_download(coef), "regression_coefficients.csv", "text/csv", use_container_width=True)
                except Exception as e:
                    st.error(f"Regression could not be estimated: {e}")

        st.divider()
        st.markdown("### STM (Structural Topic Model)")
        st.info("This Streamlit app does **not** estimate the R `stm` model natively. The regression above is post-topic-model regression. For a true STM, export the prepared corpus and metadata below and run the supplied R template. STM jointly models topic prevalence/content with document metadata and is especially useful when metadata effects are a central inferential question.")

        stm_export_cols = [text_col] + [c for c in df.columns if c in reg_df.columns and c != text_col]
        stm_ready = reg_df[stm_export_cols].copy()
        stm_ready.insert(0, "doc_id", np.arange(1, len(stm_ready) + 1))
        r_template = f'''# STM template generated by Social Text Intelligence Lab
# install.packages("stm")
library(stm)

d <- read.csv("stm_input.csv", stringsAsFactors = FALSE)
processed <- textProcessor(d${text_col}, metadata = d)
prep <- prepDocuments(processed$documents, processed$vocab, processed$meta)

# Replace K and prevalence formula with your research design.
K <- 5
fit <- stm(prep$documents, prep$vocab, K = K,
           prevalence = ~ 1,
           data = prep$meta, init.type = "Spectral")

labelTopics(fit)
plot(fit, type = "summary")

# Example metadata effect after adding predictors to prevalence above:
# eff <- estimateEffect(1:K ~ platform + brand + rating, fit, meta = prep$meta, uncertainty = "Global")
# summary(eff)
'''
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Download STM-ready CSV", make_download(stm_ready), "stm_input.csv", "text/csv", use_container_width=True)
        c2.download_button("⬇️ Download STM R template", r_template.encode("utf-8"), "run_stm.R", "text/plain", use_container_width=True)

with tab6:
    st.subheader(f"Theory-guided lens · {lens_name}")
    st.write(lens["description"])
    if lens["keywords"]:
        st.markdown("**Current construct dictionary:** " + ", ".join(f"`{k}`" for k in lens["keywords"]))
    else:
        st.info("Add keywords in the sidebar to activate the custom construct lens.")

    c1,c2 = st.columns(2)
    with c1:
        fig = px.histogram(filtered, x="subject_relevance", nbins=25, title=f"{lens_name} relevance distribution", labels={"subject_relevance":"Relevance score (0–100)"})
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        rel_band = pd.cut(filtered["subject_relevance"], bins=[-0.1,10,25,50,75,100], labels=["Very low","Low","Moderate","High","Very high"])
        tmp = pd.DataFrame({"band": rel_band, "sentiment": filtered["sentiment_compound"]}).groupby("band", observed=True).agg(texts=("sentiment","size"), avg_sentiment=("sentiment","mean")).reset_index()
        fig = px.bar(tmp, x="band", y="avg_sentiment", text="texts", title="Sentiment across relevance bands", labels={"band":"Relevance band","avg_sentiment":"Average sentiment"})
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Highest-relevance texts")
    high = filtered.nlargest(25, "subject_relevance")[[text_col,"subject_relevance","subject_keyword_hits","sentiment_label","sentiment_compound"]]
    st.dataframe(high, use_container_width=True, hide_index=True)

    if group_col != "None":
        g = filtered.groupby(group_col).agg(texts=(text_col,"size"), relevance=("subject_relevance","mean"), sentiment=("sentiment_compound","mean")).reset_index()
        g = g[g.texts >= 2].nlargest(25, "relevance")
        fig = px.bar(g.sort_values("relevance"), x="relevance", y=group_col, orientation="h", hover_data=["texts","sentiment"], title=f"{lens_name} relevance by {group_col}")
        st.plotly_chart(fig, use_container_width=True)

with tab7:
    st.subheader("Filtered data explorer")
    query = st.text_input("Search within text", placeholder="Type a word or phrase…")
    explorer = filtered.copy()
    if query:
        explorer = explorer[explorer[text_col].str.contains(query, case=False, na=False, regex=False)]
    default_cols = [text_col, "sentiment_label", "sentiment_compound", "subject_relevance", "word_count"]
    if group_col != "None" and group_col not in default_cols:
        default_cols.insert(0, group_col)
    selected_cols = st.multiselect("Columns to display", explorer.columns.tolist(), default=[c for c in default_cols if c in explorer.columns])
    st.dataframe(explorer[selected_cols] if selected_cols else explorer, use_container_width=True, hide_index=True, height=560)
    st.download_button("⬇️ Download all analysed rows", make_download(filtered), "analysed_social_text.csv", "text/csv", use_container_width=True)

st.divider()
st.caption("Research note: automated sentiment and topic models are exploratory measurement tools. Validate construct dictionaries, topic labels and classification quality on a human-coded sample before making confirmatory claims.")
