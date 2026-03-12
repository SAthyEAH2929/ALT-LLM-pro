import streamlit as st
import nltk
import string

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Page configuration
st.set_page_config(page_title="Plagiarism Detector", page_icon="streamlit", layout="wide")

# Title
st.title("📄 Plagiarism Detector using NLP")
st.write("Compare two texts and detect similarity using **TF-IDF and Cosine Similarity**")

# Text preprocessing
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stopwords.words('english')]
    return " ".join(tokens)

# Layout columns
col1, col2 = st.columns(2)

with col1:
    text1 = st.text_area("Enter First Text", height=200)

with col2:
    text2 = st.text_area("Enter Second Text", height=200)

st.write("")

# Button
if st.button("🔍 Check Plagiarism"):

    if text1 and text2:

        clean1 = preprocess(text1)
        clean2 = preprocess(text2)

        documents = [clean1, clean2]

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)

        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])

        score = similarity[0][0] * 100

        st.subheader("Similarity Score")

        # Progress bar
        st.progress(int(score))

        st.metric(label="Plagiarism Percentage", value=f"{score:.2f}%")

        # Result messages
        if score < 30:
            st.success("✅ Not plagiarism")
        elif score < 60:
            st.info("⚠ Slight similarity")
        elif score < 80:
            st.warning("⚠ Possible plagiarism")
        else:
            st.error("❌ High plagiarism detected")

    else:
        st.warning("Please enter both texts to check plagiarism.")