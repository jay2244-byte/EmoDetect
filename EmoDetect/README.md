# EmoDetect: AI-Powered Emotion Detection from Text

EmoDetect is an AI-powered system designed to classify the emotional tone of text into categories such as joy, sadness, anger, fear, and more. It uses Natural Language Processing (NLP) techniques and Machine Learning to understand the underlying sentiment of a given sentence or paragraph.

## 🔷 Features
- **Text Preprocessing**: Cleaning, tokenization, stopword removal, and lemmatization.
- **Machine Learning**: Utilizes a Multinomial Naive Bayes model for efficient text classification.
- **Interactive Exploration**: Includes a Jupyter Notebook for data visualization and distribution analysis.
- **Real-time Prediction**: CLI tool to predict emotions from user input.

## 🔷 Tech Stack
- **Python**
- **Libraries**: Pandas, Scikit-Learn, NLTK, Matplotlib, Seaborn
- **Model**: TF-IDF Vectorization + Naive Bayes

## 🔷 Installation

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd EmoDetect
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🔷 Usage

### 1. Data Preprocessing & Training
First, clean the raw dataset and train the model:
```bash
python src/preprocessing.py
python src/train.py
```
This will generate the processed data and save the trained model artifacts (`emotion_model.pkl` and `tfidf_vectorizer.pkl`) in the `data/` folder.

### 2. Making Predictions
Run the prediction script with any text:
```bash
python src/predict.py "I am absolutely thrilled about this news!"
```

### 3. Data Exploration
To visualize the dataset and model performance, open the Jupyter Notebook:
```bash
jupyter notebook notebooks/exploration.ipynb
```

## 🔷 Project Structure
```text
EmoDetect/
├── data/               # Raw and processed datasets, saved models
├── notebooks/          # Jupyter notebooks for exploration
├── src/                # Source code for preprocessing, training, and prediction
├── Final_Report.md     # Detailed summary of the project approach
├── README.md           # Project overview and setup guide
└── requirements.txt    # Python dependencies
```

## 🔷 Dataset
The project currently uses the **Emotion Dataset** (approx. 40,000 samples) containing various sentiments mapped from social media text.
