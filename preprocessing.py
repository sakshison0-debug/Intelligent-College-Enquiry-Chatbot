
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Initialize Porter Stemmer
stemmer = PorterStemmer()

# Function to preprocess user text
def preprocess_text(text):

    # Convert text into lowercase
    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # Split text into words (Tokenization)
    words = text.split()

    # Remove stopwords
    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    # Apply stemming
    words = [
        stemmer.stem(word)
        for word in words
    ]

    # Return processed text
    return " ".join(words)
