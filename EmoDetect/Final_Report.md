# Final Report: AI-Powered Emotion Detection

## Project Overview
The objective was to build an AI model capable of classifying the emotional tone of text into categories like happiness, sadness, anger, and more.

## Approach

### 1. Data Collection
Used a publicly available dataset of tweets annotated with emotions. The dataset contains ~40,000 samples with 13 different sentiment labels.

### 2. Text Preprocessing
A robust pipeline was implemented to clean raw text:
- **Lowercasing**: Standardizing text.
- **Cleaning**: Removing special characters, numbers, and punctuation.
- **Tokenization**: Breaking sentences into words.
- **Stopword Removal**: Removing common words (e.g., "is", "the") that don't add emotional value.
- **Lemmatization**: Reducing words to their base forms (e.g., "happier" -> "happy").

### 3. Feature Extraction
Used **TF-IDF (Term Frequency-Inverse Document Frequency)** to vectorize the text. This converts words into numerical features based on their importance in the document and across the entire dataset.

### 4. Model Building
- **Model**: Multinomial Naive Bayes.
- **Rationale**: NB is highly efficient for text classification tasks and serves as an excellent baseline.
- **Training**: 80/20 train-test split.

## Results
- **Validation Accuracy**: ~35%
- **Evaluation**: Given the multi-class nature (13 labels) and the inherent ambiguity of short tweets, 35% is a significant improvement over a random baseline (1/13 ≈ 7.7%).

## Sample Predictions
| Input | Predicted Emotion |
|-------|-------------------|
| "I am so happy" | love |
| "I am very sad" | sadness |
| "I hate this" | hate |

## Future Improvements
- Implement an **LSTM** or **Transformer (BERT)** based model for better context understanding.
- Fine-tune hyperparameters of the TF-IDF vectorizer.
- Use a dataset with more balanced emotion classes.
