import pickle
import sys
import os
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Add the src directory to the path so we can import preprocessing
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Suppress NLTK download messages if still appearing
import nltk
nltk_data_path = os.path.join(os.path.expanduser('~'), 'AppData', 'Roaming', 'nltk_data')
if not os.path.exists(nltk_data_path):
     nltk.download('stopwords', quiet=True)
     nltk.download('wordnet', quiet=True)
     nltk.download('omw-1.4', quiet=True)

from src.preprocessing import clean_text

def predict_emotion(text, model_path='data/emotion_model.pkl', vectorizer_path='data/tfidf_vectorizer.pkl'):
    # Adjust paths to be relative to where the script is run or absolute
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, model_path)
    vectorizer_path = os.path.join(base_dir, vectorizer_path)

    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        print(f"Error: Model or vectorizer not found at {model_path} / {vectorizer_path}")
        return "Unknown"

    # Load artifacts
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
        
    # Preprocess input
    cleaned_text = clean_text(text)
    
    # Vectorize
    vectorized_text = vectorizer.transform([cleaned_text])
    
    # Predict
    prediction = model.predict(vectorized_text)[0]
    return prediction

if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        print(f"Input: {text}")
        prediction = predict_emotion(text)
        print(f"Predicted Emotion: {prediction}")
    else:
        print("Usage: python src/predict.py <text>")
        print("Example: python src/predict.py I am feeling great today")
