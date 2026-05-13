# Import libraries
import pandas as pd
import numpy
import spacy
import torch
import emoji
import transformers
from torch.nn.utils.rnn import pad_sequence
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# Read Dataset
df = pd.read_csv("fake_reviews_dataset.csv")

# PREPROCESSING (part 1, for all models)
nlp = spacy.load("en_core_web_sm")

# Noise reduction, lemmatization, and tokenization
# Define the all-in-one function
def preprocess_reviews(text):
    text = emoji.demojize(str(text), delimiters=(" ", " ")) # converting emojis to texts
    doc = nlp(text) # this line tokenizes all the words, pos tags them, lemmatizes them, and assigns their attributes
    cleaned_tokens = [token.lemma_.lower() for token in doc if token.is_alpha or "_" in token.text] # to lower uppercase letters and only include letters (no digits, special characters, and punctuations)
    
    return cleaned_tokens

# PREPROCESSING (part 2, for specific models)

# Stopword removal function (for Logistic Regression, maybe for Bi-LSTM if it made the model predict better)
def remove_stopwords(tokens):
    return [t for t in tokens if not nlp.vocab[t].is_stop]

# Sequence handling (for Logistic Regression and Bi-LSTM)

# Define function for Logistic Regression (it uses TF-IDF in a process called Vectorization)
'''TF-IDF creates a sparse matrix by treating text as a "bag of words"'''
def handle_seq_lr(corpus):
    tfidf = TfidfVectorizer(max_features=5000)
    X_baseline = tfidf.fit_transform(corpus)
    return X_baseline, tfidf

# Define function for Bi-LSTM
'''Uses padding and truncating'''
def handle_seq_bilstm(tokenized_reviews, word_to_idx, max_len=100):
    sequences = []
    
    for tokens in tokenized_reviews:
        # idx 0 is normally reserved for padding
        idx_seq = [word_to_idx.get(token, 0) for token in tokens]
        
        # ensure seq doesn't exceed max_len (this the truncating part)
        idx_seq = idx_seq[:max_len]
        
        sequences.append(torch.tensor(idx_seq))
    
    # pad the shorter reviews with zeros to reach fixed len (this the padding part)
    # batch_first=True just makes output shape in (batch, seq_len)
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0)
    
    # if the padded seq still shorter than max_len, pad the rest
    if padded_sequences.size(1) < max_len:
        padding = torch.zeros((padded_sequences.size(0), max_len - padded_sequences.size(1)), dtype=torch.long)
        padded_sequences = torch.cat([padded_sequences, padding], dim=1)
        
    return padded_sequences

# Apply the core preprocessing function
df['tokens'] = [preprocess_reviews(text) for text in nlp.pipe(df['text_'], batch_size=500)]

# Phase 1 ~~~~ Statistical Baseline
df['baseline_tokens'] = df['tokens'].apply(remove_stopwords)
df['baseline_text'] = df['baseline_tokens'].apply(lambda x: " ".join(x)) # cvt tokens back to string for TF-IDF

# Filter out empty reviews
df = df[df['baseline_text'].str.strip().str.len() > 0].copy()

# Reset index so X and y stay aligned 
df = df.reset_index(drop=True)

# Double check: if df is empty now, your preprocessing functions are too strict!
if df.empty:
    raise ValueError("All reviews were filtered out! Check your 'is_alpha' or 'remove_stopwords' logic.")

X, tfidf_vectorizer = handle_seq_lr(df['baseline_text'])
y = df['label'].map({'CG': 1, 'OR': 0}) # CG means computer-generated, OR original reviews

# ~~~-Training phase-~~~~
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Logistic Regression Model :))")
baseline_model = LogisticRegression(max_iter=1000)
baseline_model.fit(X_train, y_train)

# ~~~-Evaluation phase~~~-
y_pred = baseline_model.predict(X_test)
y_prob = baseline_model.predict_proba(X_test)[:, 1]

print("\n--- Phase 1: Baseline Metrics ---")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")