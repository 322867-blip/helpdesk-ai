from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="💠",
    layout="wide"
)


# ==========================================
# CUSTOM DESIGN / CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e6edf7;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #f1f5ff !important;
}

p, label, span {
    color: #b8c4d9;
}

.hero {
    background: linear-gradient(135deg, #17243b, #101a2d);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #263752;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.hero-subtitle {
    font-size: 17px;
    color: #a8bad4;
}

.hero-tag {
    color: #61a5ff;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 2px;
}

.metric-card {
    background: #131e31;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #263752;
    min-height: 125px;
}

.metric-label {
    color: #8fa4c2;
    font-size: 13px;
    margin-bottom: 8px;
}

.metric-value {
    color: #ffffff;
    font-size: 30px;
    font-weight: 800;
}

.section-header {
    color: #f1f5ff;
    font-size: 23px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

.category-card {
    background: #131e31;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #263752;
    min-height: 125px;
}

.category-title {
    color: #eaf1ff;
    font-size: 17px;
    font-weight: 700;
}

.category-count {
    color: #ffffff;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.category-description {
    color: #91a5c1;
    font-size: 13px;
}

.result-card {
    background: #14243a;
    border: 1px solid #2e5b91;
    border-radius: 15px;
    padding: 25px;
    margin-top: 20px;
}

.result-label {
    color: #8cbcff;
    font-size: 13px;
    letter-spacing: 1px;
    font-weight: 700;
}

.result-value {
    color: #ffffff;
    font-size: 30px;
    font-weight: 800;
    margin-top: 5px;
}

div[data-testid="stTextArea"] textarea {
    background-color: #111b2c !important;
    color: #ffffff !important;
    border: 1px solid #30415d !important;
    border-radius: 12px !important;
}

div[data-testid="stTextArea"] textarea:focus {
    border: 1px solid #4c9aff !important;
    box-shadow: 0 0 0 1px #4c9aff !important;
}

.stButton > button {
    background: linear-gradient(90deg, #2878e5, #499bff);
    color: white !important;
    border: none;
    border-radius: 10px;
    height: 50px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #398af5, #67b0ff);
    border: none;
    transform: translateY(-1px);
}

div[data-testid="stExpander"] {
    background-color: #131e31;
    border: 1px solid #263752;
    border-radius: 12px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: #263752;
}

.footer {
    text-align: center;
    color: #6f829f;
    font-size: 12px;
    padding-top: 25px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">AI SUPPORT AUTOMATION</div>
    <div class="hero-title">HelpDesk AI</div>
    <div class="hero-subtitle">
        Intelligent support ticket classification powered by machine learning.
        Quickly identify and organize customer requests.
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATASET
# ==========================================

DATA_FILE = Path(__file__).parent / "tickets.csv"

if not DATA_FILE.exists():
    st.error(
        "tickets.csv was not found. Place it in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_FILE.read_text(encoding="utf-8")
    df = pd.read_csv(DATA_FILE)
except Exception:
    st.error("Unable to read tickets.csv. Please check your CSV formatting.")
    st.stop()


# ==========================================
# VALIDATE DATA
# ==========================================

required_columns = ["request", "category"]

valid_categories = [
    "Technology",
    "Billing",
    "Account Access"
]

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

if not all(column in df.columns for column in required_columns):
    st.error("Your CSV must contain the columns 'request' and 'category'.")
    st.stop()

if df[required_columns].isnull().any().any():
    st.error("Your CSV contains missing values. Please correct your dataset.")
    st.stop()

if df["request"].astype(str).str.strip().eq("").any():
    st.error("Your dataset contains blank requests.")
    st.stop()

if df["category"].astype(str).str.strip().eq("").any():
    st.error("Your dataset contains blank categories.")
    st.stop()

if len(df) != 90:
    st.error(f"Dataset error: expected 90 requests, found {len(df)}.")
    st.stop()

if not df["category"].isin(valid_categories).all():
    st.error("Your dataset contains categories that are not allowed.")
    st.stop()

category_counts = df["category"].value_counts().to_dict()

if category_counts != expected_counts:
    st.error(
        "Dataset error: you need exactly 30 Technology, "
        "30 Billing, and 30 Account Access requests."
    )
    st.stop()


# ==========================================
# TRAIN MODEL
# ==========================================

@st.cache_data
def train_model(csv_contents):

    data = pd.read_csv(DATA_FILE)

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_model(csv_contents)


# ==========================================
# DASHBOARD METRICS
# ==========================================

st.markdown('<div class="section-header">System Overview</div>', unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">TOTAL TRAINING DATA</div>
        <div class="metric-value">90</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">MODEL TEST ACCURACY</div>
        <div class="metric-value">{accuracy:.1%}</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">TEST SAMPLES</div>
        <div class="metric-value">{test_examples}</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# CATEGORY BREAKDOWN
# ==========================================

st.markdown('<div class="section-header">Request Categories</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="category-card">
        <div class="category-title">💻 Technology</div>
        <div class="category-count">30</div>
        <div class="category-description">Hardware, software, crashes, and device issues</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="category-card">
        <div class="category-title">💳 Billing</div>
        <div class="category-count">30</div>
        <div class="category-description">Payments, invoices, charges, and refunds</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="category-card">
        <div class="category-title">🔐 Account Access</div>
        <div class="category-count">30</div>
        <div class="category-description">Passwords, login, and account recovery</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# CLASSIFICATION SECTION
# ==========================================

st.markdown('<div class="section-header">Ticket Classifier</div>', unsafe_allow_html=True)

st.markdown("""
Enter a support request below. The AI will analyze the wording
and predict which department should handle it.
""")

request_text = st.text_area(
    "Support Request",
    height=180,
    placeholder="Example: My laptop keeps freezing whenever I open applications..."
)

classify_button = st.button("✦  Classify Request", use_container_width=True)

if classify_button:

    if not request_text.strip():
        st.warning("Please enter a request before clicking classify.")

    else:

        prediction = model.predict([request_text.strip()])[0]

        category_icons = {
            "Technology": "💻",
            "Billing": "💳",
            "Account Access": "🔐"
        }

        icon = category_icons.get(prediction, "📌")

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">AI CLASSIFICATION RESULT</div>
            <div class="result-value">{icon} {prediction}</div>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# EXAMPLES
# ==========================================

st.markdown('<div class="section-header">Try an Example</div>', unsafe_allow_html=True)

with st.expander("Example 1 — Technology"):
    st.write("My computer keeps crashing whenever I open a game.")

with st.expander("Example 2 — Billing"):
    st.write("I was charged twice for my monthly subscription.")

with st.expander("Example 3 — Account Access"):
    st.write("I forgot my password and cannot sign into my account.")


# ==========================================
# HOW IT WORKS
# ==========================================

st.markdown('<div class="section-header">How It Works</div>', unsafe_allow_html=True)

with st.expander("View the AI process"):
    st.markdown("""
    **01 — Data Loading**  
    The app loads 90 fictional support requests from `tickets.csv`.

    **02 — Data Validation**  
    It checks the dataset structure, missing values, and category totals.

    **03 — Text Processing**  
    TF-IDF converts request text into numerical features.

    **04 — Model Training**  
    Logistic Regression learns patterns from 80% of the data.

    **05 — Model Testing**  
    The remaining 20% is used to calculate test accuracy.

    **06 — Prediction**  
    The trained model predicts Technology, Billing, or Account Access
    for a new request.
    """)


# ==========================================
# DISCLAIMER
# ==========================================

st.warning(
    "Classroom prototype trained on fictional examples. Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.caption(
    "Accuracy measures performance on fictional test data, "
    "not confidence in an individual prediction."
)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    HELPDESK AI • CLASSROOM MACHINE LEARNING PROJECT
</div>
""", unsafe_allow_html=True)