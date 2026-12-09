<div align="center">

# Game Review Sentiment Analysis System

A Python desktop app that reads a video game review and predicts whether it is positive or negative.

<img src="https://skillicons.dev/icons?i=py,sklearn" alt="Python, scikit-learn" />

</div>

## Overview

The model is trained on Steam user reviews. Review text is cleaned, stemmed and turned into TF-IDF features, then a logistic regression classifier predicts the sentiment. A Tkinter app wraps the saved model so anyone can paste a review and see the result with its confidence.

## Features

- **Balanced training data:** positive and negative reviews are sampled equally (up to 50,000 each) so the model is not biased towards the larger class.
- **Text preprocessing:** lowercasing, removal of non-letters, English stop word removal and Porter stemming.
- **TF-IDF with bigrams:** up to 12,000 unigram and bigram features.
- **Logistic regression classifier** with an 80/20 stratified train/test split.
- **Desktop app:** paste a review, click **Analyze**, and see the label with positive and negative probabilities.
- **Confusion matrix** saved after training and viewable from inside the app.

## Tech stack

| Area | Tools |
| :--- | :--- |
| Language | Python |
| Machine learning | scikit-learn (`TfidfVectorizer`, `LogisticRegression`) |
| NLP | NLTK (stop words, Porter stemmer) |
| Data | pandas |
| Interface | Tkinter, Pillow |
| Charts | Matplotlib |

## Getting started

### Prerequisites

- Python 3.10 or later

### Install

```bash
git clone https://github.com/siddiqrossli/Game-Review-Sentiment-Analysis-System.git
cd Game-Review-Sentiment-Analysis-System
pip install pandas scikit-learn nltk matplotlib pillow
```

### Run the app

A trained model (`game_sentiment_model.pkl`) is already included, so the app runs straight away:

```bash
python main_gui.py
```

### Retrain the model (optional)

1. Place a Steam reviews CSV named `steam_reviews.csv` in the project folder. It needs a `review_text` column and a `review_score` column (1 for positive, 0 or -1 for negative).
2. Run:

   ```bash
   python model_train.py
   ```

   This prints the test accuracy and overwrites `game_sentiment_model.pkl` and `confusion_matrix.png`.

## Results

Confusion matrix on the held-out test set:

<img src="confusion_matrix.png" alt="Confusion matrix" width="400" />

## Project structure

```text
.
├── main_gui.py                # Tkinter app for live predictions
├── model_train.py             # Data loading, preprocessing, training and evaluation
├── game_sentiment_model.pkl   # Saved model, vectoriser, stop words and stemmer
└── confusion_matrix.png       # Evaluation output from training
```

## Author

**Muhamad Siddiq Rossli** · [Portfolio](https://siddiqrossli.vercel.app/) · [GitHub](https://github.com/siddiqrossli)
