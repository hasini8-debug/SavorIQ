import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Savoriq | Restaurant Review Analyzer",
    page_icon="🍊",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #FFF5E9;
    color: #171412;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1100px;
}

/* Hero section */
.hero {
    background: #34302D;
    padding: 38px;
    border-radius: 22px;
    color: #FFF5E9;
    margin-bottom: 28px;
}

.hero h1 {
    color: #FF8A24;
    font-size: 46px;
    margin-bottom: 5px;
    letter-spacing: 2px;
}

.hero h2 {
    color: #FFF5E9;
    font-size: 27px;
}

.hero p {
    color: #F9D8B9;
    font-size: 17px;
}

/* Section headings */
.section-title {
    color: #34302D;
    font-size: 25px;
    font-weight: 700;
    margin-top: 18px;
}

/* Review input box */
.stTextArea textarea {
    background-color: #FFF0DF !important;
    color: #171412 !important;
    border: 1.5px solid #E9B98F !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    caret-color: #D95B20 !important;
}

.stTextArea textarea::placeholder {
    color: #75675D !important;
    opacity: 1 !important;
}

.stTextArea textarea:focus {
    border: 2px solid #FF8A24 !important;
    box-shadow: 0 0 0 1px #FF8A24 !important;
}

/* Analyze button */
div.stButton > button {
    background-color: #FF8A24;
    color: #171412;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
    transition: 0.2s;
}

div.stButton > button:hover {
    background-color: #D95B20;
    color: white;
    border: none;
}

/* Result cards */
.result-card {
    padding: 25px;
    border-radius: 16px;
    margin-top: 20px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}

.positive {
    background-color: #F9D8B9;
    color: #34302D;
    border: 2px solid #FF8A24;
}

.negative {
    background-color: #EBC4B5;
    color: #34302D;
    border: 2px solid #A94732;
}

/* Feature cards */
.feature-card {
    background: #F9D8B9;
    padding: 22px;
    border-radius: 15px;
    height: 190px;
    box-sizing: border-box;
    border-bottom: 4px solid #D95B20;
    margin-bottom: 15px;
}

.feature-card h3 {
    color: #A94732;
    font-size: 19px;
    margin-bottom: 10px;
}

.feature-card p {
    color: #34302D;
    font-size: 15px;
    line-height: 1.5;
}

/* Footer */
.footer {
    text-align: center;
    color: #A94732;
    padding: 28px;
    font-size: 14px;
    border-top: 1px solid #E9B98F;
    margin-top: 35px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_resources():
    nltk.download("stopwords", quiet=True)

    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    stop_words = set(stopwords.words("english"))
    stop_words = stop_words - {"not", "no", "nor"}

    stemmer = PorterStemmer()

    return model, vectorizer, stop_words, stemmer


model, tfidf, stop_words, ps = load_resources()


# ---------------- TEXT PREPROCESSING ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in stop_words
    ]

    return ' '.join(words)


# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🍊 SAVORIQ</h1>
    <h2>Understand Every Review.</h2>
    <p>
        Discover customer opinions through intelligent
        restaurant review sentiment analysis.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- REVIEW INPUT ----------------
st.markdown(
    '<div class="section-title">Analyze a Customer Review</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter your restaurant experience below to identify "
    "its overall sentiment."
)

review = st.text_area(
    "Write your review",
    placeholder="Share your restaurant experience here...",
    height=160,
    max_chars=1000
)

st.caption(f"Characters entered: {len(review)} / 1000")


# ---------------- PREDICTION ----------------
if st.button("Analyze Sentiment →"):

    if not review.strip():
        st.warning("Please enter a review before analyzing.")

    else:
        cleaned_review = clean_text(review)
        review_vector = tfidf.transform([cleaned_review])

        prediction = model.predict(review_vector)[0]

        st.markdown("---")

        st.markdown(
            '<div class="section-title">Analysis Result</div>',
            unsafe_allow_html=True
        )

        if prediction == 1:
            st.markdown("""
            <div class="result-card positive">
                😊 Positive Sentiment
                <p style="font-size:15px;font-weight:normal;">
                    This review is classified as positive.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="result-card negative">
                ☹️ Negative Sentiment
                <p style="font-size:15px;font-weight:normal;">
                    This review is classified as negative.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "Note: Savoriq currently supports binary sentiment "
            "classification. Neutral or mixed reviews are assigned "
            "to either the positive or negative category."
        )


# ---------------- PROJECT FEATURES ----------------
st.markdown("---")

st.markdown(
    '<div class="section-title">About Savoriq</div>',
    unsafe_allow_html=True
)

st.write(
    "Explore the technologies and techniques that power "
    "our restaurant review analysis system."
)

# First row
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h3>📊 01. Exploratory Data Analysis</h3>
        <p>
        Examines the review dataset, studies sentiment distribution and visualizes review lengths.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h3>🧹 02. Text Preprocessing</h3>
        <p>
        Uses text cleaning, stopword removal and stemming
        to prepare customer reviews for machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <h3>🔠 03. TF-IDF Vectorization</h3>
        <p>
        Converts textual reviews into numerical features
        based on the importance of words.
        </p>
    </div>
    """, unsafe_allow_html=True)


# Second row
col4, col5, col6 = st.columns(3)

with col4:
    st.markdown("""
    <div class="feature-card">
        <h3>🤖 04. Machine Learning</h3>
        <p>
        Trains and compares Naive Bayes and Logistic Regression
        to identify the best-performing classification model.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown("""
    <div class="feature-card">
        <h3>📈 05. Model Evaluation</h3>
        <p>
        Evaluates model performance using accuracy,
        precision, recall, F1-score and confusion matrices.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown("""
    <div class="feature-card">
        <h3>💬 06. Sentiment Prediction</h3>
        <p>
        Analyzes new customer reviews and classifies
        their sentiment as positive or negative.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    <strong>SAVORIQ</strong><br>
    Restaurant Review Sentiment Analysis<br><br>
    © 2026 Savoriq. 
    Designed and developed by Hasini.
</div>
""", unsafe_allow_html=True)