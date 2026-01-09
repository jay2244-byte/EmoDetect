import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

def train_model(data_path, model_path, vectorizer_path):
    print("Loading processed data...")
    if not os.path.exists(data_path):
        print(f"Error: File not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    
    # Ensure no NaN values in text
    if 'cleaned_text' not in df.columns:
        print("Error: 'cleaned_text' column not found.")
        return
        
    df = df.dropna(subset=['cleaned_text'])
    
    # Determine label column
    if 'sentiment' in df.columns:
        y = df['sentiment']
    elif 'label' in df.columns:
        y = df['label']
    else:
        print("Error: Label column (sentiment/label) not found.")
        return

    X = df['cleaned_text']

    print(f"Training on {len(df)} samples...")
    print(f"Classes: {y.unique()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Extraction
    print("Vectorizing text...")
    tfidf = TfidfVectorizer(max_features=5000)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)
    
    # Model Training
    print("Training Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # Evaluation
    print("Evaluating model...")
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model and vectorizer
    print("Saving model artifacts...")
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(tfidf, f)
        
    print("Done.")

if __name__ == "__main__":
    # Ensure data directory exists for artifacts
    if not os.path.exists('data'):
        os.makedirs('data')
    train_model('data/processed_emotion_dataset.csv', 'data/emotion_model.pkl', 'data/tfidf_vectorizer.pkl')
