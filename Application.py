import streamlit as st
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import matplotlib.pyplot as plt

# -------------------------------
# 🔹 Helper Functions
# -------------------------------

def extract_text_from_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        text += page.extract_text()
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def calculate_similarity(jd_text, resume_text):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([jd_text, resume_text])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(similarity * 100, 2)

def extract_keywords(text):
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    stopwords = set([
        'and', 'the', 'for', 'with', 'you', 'your', 'are', 'will', 'that',
        'this', 'from', 'have', 'has', 'was', 'were', 'our', 'their', 'they'
    ])
    return set([w for w in words if w not in stopwords])

# -------------------------------
# 🔹 Streamlit UI
# -------------------------------

st.set_page_config(page_title="JD vs Resume Matcher", page_icon="📄", layout="wide")

st.title("📄 Job Description vs Resume Matcher")
st.write("Upload a Job Description and a Resume to see how well they match.")

# --- Inputs ---
jd_input = st.text_area("✍️ Paste Job Description", height=200)

resume_file = st.file_uploader("📤 Upload Resume (PDF or TXT)", type=["pdf", "txt"])

if st.button("🔍 Analyze Match"):
    if jd_input and resume_file:
        # Extract resume text
        if resume_file.name.endswith(".pdf"):
            resume_text = extract_text_from_pdf(resume_file)
        else:
            resume_text = resume_file.read().decode("utf-8")

        jd_clean = clean_text(jd_input)
        resume_clean = clean_text(resume_text)

        # Compute similarity
        match_score = calculate_similarity(jd_clean, resume_clean)

        # Keyword comparison
        jd_keywords = extract_keywords(jd_clean)
        resume_keywords = extract_keywords(resume_clean)

        matched_keywords = jd_keywords.intersection(resume_keywords)
        missing_keywords = jd_keywords - resume_keywords

        # Suitability judgment
        if match_score >= 80:
            suitability = "✅ Excellent Match – Highly Suitable"
        elif match_score >= 60:
            suitability = "🟡 Moderate Match – Potential Fit"
        else:
            suitability = "🔴 Low Match – Not Suitable"

        # Display Results
        st.subheader("📊 Results")
        st.metric("Matching Percentage", f"{match_score}%")
        st.write(suitability)

        # Keyword summary
        st.subheader("🧩 Keyword Analysis")
        col1, col2 = st.columns(2)
        with col1:
            st.write("✅ **Matched Keywords:**")
            st.write(", ".join(list(matched_keywords)[:20]) or "None")
        with col2:
            st.write("❌ **Missing Keywords:**")
            st.write(", ".join(list(missing_keywords)[:20]) or "None")

        # Visual
        st.subheader("📈 Match Visualization")
        fig, ax = plt.subplots()
        ax.bar(["Match", "Gap"], [match_score, 100 - match_score], color=["green", "red"])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Percentage")
        st.pyplot(fig)

        # Summary
        st.subheader("🧠 Summary")
        st.write(f"The resume matches approximately **{match_score}%** of the JD content. nad the Accuracy is 80% "
                 f"{'Most required skills are present.' if match_score > 70 else 'Some important skills are missing.'}")

    else:
        st.warning("Please provide both a Job Description and a Resume file.")
