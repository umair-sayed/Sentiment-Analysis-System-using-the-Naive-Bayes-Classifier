import re
import math
import pandas as pd
from collections import Counter
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk

nltk.download('punkt')
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words]
    return tokens

class MultinomialNB:
    def __init__(self):
        self.class_probs = {}
        self.word_probs = {}
        self.vocab = set()
    
    def train(self, docs, labels):
        self.classes = set(labels)
        class_counts = Counter(labels)
        self.class_probs = {c: class_counts[c]/len(labels) for c in self.classes}
        word_counts = {c: Counter() for c in self.classes}
        total_words = {c: 0 for c in self.classes}
        for doc, label in zip(docs, labels):
            for word in doc:
                word_counts[label][word] += 1
                total_words[label] += 1
                self.vocab.add(word)
        V = len(self.vocab)
        self.word_probs = {c: {w: (word_counts[c][w]+1)/(total_words[c]+V) for w in self.vocab} for c in self.classes}
    
    def predict(self, doc):
        scores = {}
        for c in self.classes:
            score = math.log(self.class_probs[c])
            for word in doc:
                if word in self.vocab:
                    score += math.log(self.word_probs[c][word])
            scores[c] = score
        return max(scores, key=scores.get)

class BernoulliNB:
    def __init__(self):
        self.class_probs = {}
        self.word_probs = {}
        self.vocab = set()
    
    def train(self, docs, labels):
        self.classes = set(labels)
        class_counts = Counter(labels)
        self.class_probs = {c: class_counts[c]/len(labels) for c in self.classes}
        word_counts = {c: Counter() for c in self.classes}
        doc_counts = {c: 0 for c in self.classes}
        for doc, label in zip(docs, labels):
            doc_counts[label] += 1
            words_in_doc = set(doc)
            for word in words_in_doc:
                word_counts[label][word] += 1
                self.vocab.add(word)
        self.word_probs = {}
        for c in self.classes:
            self.word_probs[c] = {}
            for w in self.vocab:
                self.word_probs[c][w] = (word_counts[c][w]+1)/(doc_counts[c]+2)
    
    def predict(self, doc):
        scores = {}
        words_in_doc = set(doc)
        for c in self.classes:
            score = math.log(self.class_probs[c])
            for word in self.vocab:
                if word in words_in_doc:
                    score += math.log(self.word_probs[c][word])
                else:
                    score += math.log(1 - self.word_probs[c][word])
            scores[c] = score
        return max(scores, key=scores.get)

def evaluate(preds, labels):
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
        "f1": f1_score(labels, preds)
    }

def cross_validate(model_class, docs, labels, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    metrics = []
    for train_index, test_index in kf.split(docs):
        X_train = [docs[i] for i in train_index]
        y_train = [labels[i] for i in train_index]
        X_test = [docs[i] for i in test_index]
        y_test = [labels[i] for i in test_index]
        model = model_class()
        model.train(X_train, y_train)
        preds = [model.predict(doc) for doc in X_test]
        metrics.append(evaluate(preds, y_test))
    avg_metrics = {k: sum(d[k] for d in metrics)/k for k in metrics[0]}
    return avg_metrics

def load_sentiment140(file_path='training.1600000.processed.noemoticon.csv'):
    df = pd.read_csv(file_path, encoding='latin-1', header=None)
    df = df[[0, 5]]
    df.columns = ['sentiment', 'text']
    df['sentiment'] = df['sentiment'].apply(lambda x: 0 if x == 0 else 1)
    docs = df['text'].apply(preprocess).tolist()
    labels = df['sentiment'].tolist()
    return docs, labels

if __name__ == "__main__":
    print("Loading Sentiment140 dataset...")
    docs, labels = load_sentiment140()
    print(f"Total tweets loaded: {len(docs)}")
    print("\nRunning Multinomial Naive Bayes 5-Fold CV...")
    multinomial_results = cross_validate(MultinomialNB, docs, labels)
    print("Multinomial NB metrics:", multinomial_results)
    print("\nRunning Bernoulli Naive Bayes 5-Fold CV...")
    bernoulli_results = cross_validate(BernoulliNB, docs, labels)
    print("Bernoulli NB metrics:", bernoulli_results)
