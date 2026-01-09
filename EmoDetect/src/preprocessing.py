import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure necessary NLTK data is downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4', quiet=True)

def load_data(filepath):
    """Loads the dataset from csv."""
    df = pd.read_csv(filepath)
    return df

def clean_text(text):
    """
    Applies text preprocessing:
    - Lowercase
    - Remove special characters
    - Remove stopwords
    - Lemmatization
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove special characters and numbers (keep only letters)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenization (split by space)
    tokens = text.split()
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return " ".join(tokens)

def preprocess_dataset(input_path, output_path):
    print(f"Loading data from {input_path}...")
    try:
        df = load_data(input_path)
    except FileNotFoundError:
        print(f"Error: File not found at {input_path}")
        return

    # Check for expected prediction columns.
    # The dataset typically has 'content' or 'text'.
    text_col = None
    if 'content' in df.columns:
        text_col = 'content'
    elif 'text' in df.columns:
        text_col = 'text'
    
    if not text_col:
        print("Error: Could not find text column (expected 'content' or 'text')")
        print(f"Columns found: {df.columns}")
        return

    print(f"Found text column: '{text_col}'. Cleaning text...")
    df['cleaned_text'] = df[text_col].apply(clean_text)
    
    print(f"Saving processed data to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Done.")

if __name__ == "__main__":
    # Example usage
    preprocess_dataset('data/emotion_dataset.csv', 'data/processed_emotion_dataset.csv')
