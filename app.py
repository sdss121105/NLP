import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Title and description
st.title("🎬 IMDB Movie Review Sentiment Analysis App")
st.write("This app analyzes movie reviews and classifies them as Positive or Negative using a Naive Bayes model.")

# File uploader
uploaded_file = st.file_uploader("📁 Upload your own IMDB-style CSV file (with 'review' and 'sentiment' columns):", type="csv")

# Load dataset
@st.cache_data
def load_default_data():
    return pd.read_csv("IMDB Dataset.csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Uploaded dataset loaded successfully!")
else:
    df = load_default_data()
    st.info("ℹ Using default IMDB dataset.")

# Validate required columns
if 'review' not in df.columns or 'sentiment' not in df.columns:
    st.error("Dataset must contain 'review' and 'sentiment' columns.")
    st.stop()

# Show raw data
if st.checkbox("📄 Show Raw Data"):
    st.dataframe(df.sample(10))

# Sentiment Distribution
st.subheader("📊 Sentiment Distribution")
sentiment_counts = df['sentiment'].value_counts()
fig, ax = plt.subplots()
ax.bar(sentiment_counts.index, sentiment_counts.values, color=['green', 'red'])
ax.set_ylabel("Number of Reviews")
ax.set_xlabel("Sentiment")
st.pyplot(fig)

# Search reviews
st.subheader("🔍 Search Reviews")
keyword = st.text_input("Enter keyword to filter reviews:")
if keyword:
    filtered = df[df['review'].str.contains(keyword, case=False, na=False)]
    st.write(f"Found {filtered.shape[0]} reviews:")
    st.dataframe(filtered)

# Sentiment Prediction
st.subheader("🤖 Try Sentiment Prediction")

# Convert sentiments to binary: positive = 1, negative = 0
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# Train-test split
X = df['review']
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
@st.cache_resource
def train_model():
    pipeline = Pipeline([
        ('vectorizer', CountVectorizer(stop_words='english')),
        ('classifier', MultinomialNB())
    ])
    pipeline.fit(X_train, y_train)
    return pipeline

model = train_model()

# User input for prediction
user_review = st.text_area("✍ Enter your review below:")

if st.button("Predict Sentiment"):
    if user_review.strip() == "":
        st.warning("⚠ Please enter a valid review.")
    else:
        prediction = model.predict([user_review])[0]
        sentiment_label = "Positive 😊" if prediction == 1 else "Negative 😠"
        st.success(f"Predicted Sentiment: *{sentiment_label}*")

# Footer
st.markdown("---")
st.caption("Built with ❤ using Streamlit")
