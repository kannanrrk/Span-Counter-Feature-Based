import pandas as pd
import numpy as np
import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity

train_data = pd.read_csv("CN_Tamil_Train.csv")

texts = train_data["augmented_text"]
labels = train_data["label"]
spans = train_data["entity_tokens"]
counter_narratives = train_data["counter_narrative"]

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)

tfidf_label = TfidfVectorizer(
    analyzer='char_wb',
    ngram_range=(3,5),
    max_features=10000
)

X_label = tfidf_label.fit_transform(texts)

# Logistic Regression (Label)
LR_label = LogisticRegression(
    max_iter=2000,
    class_weight='balanced'
)
LR_label.fit(X_label, y)

# Linear SVC (Label)
LSVC_label = LinearSVC(
    class_weight='balanced',
    dual='auto'
)
LSVC_label.fit(X_label, y)


def create_token_labels(text, span):
    tokens = text.split()
    span_tokens = span.split()
    token_labels = []
    
    for token in tokens:
        if token in span_tokens:
            token_labels.append(1)
        else:
            token_labels.append(0)
    
    return tokens, token_labels


all_tokens = []
all_token_labels = []

for text, span in zip(texts, spans):
    tokens, token_labels = create_token_labels(text, span)
    all_tokens.extend(tokens)
    all_token_labels.extend(token_labels)

tfidf_token = TfidfVectorizer(
    analyzer='char_wb',
    ngram_range=(3,5)
)

X_tokens = tfidf_token.fit_transform(all_tokens)
y_tokens = np.array(all_token_labels)

span_model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced'
)
span_model.fit(X_tokens, y_tokens)

X_train_vectors = tfidf_label.transform(texts)

def retrieve_counter_narrative(test_text, k=3):
    test_vector = tfidf_label.transform([test_text])
    similarities = cosine_similarity(test_vector, X_train_vectors)

    top_k_indices = similarities.argsort()[0][-k:]
    chosen_index = random.choice(top_k_indices)

    return counter_narratives.iloc[chosen_index]


def predict_pipeline(text, label_model):

    # ----- LABEL PREDICTION -----
    X_input = tfidf_label.transform([text])
    label_pred = label_model.predict(X_input)[0]
    label_name = label_encoder.inverse_transform([label_pred])[0]

    # ----- SPAN PREDICTION -----
    tokens = text.split()
    X_tok = tfidf_token.transform(tokens)
    span_preds = span_model.predict(X_tok)

    predicted_span_tokens = [
        token for token, pred in zip(tokens, span_preds) if pred == 1
    ]

    predicted_span = " ".join(predicted_span_tokens)

    # ----- COUNTER NARRATIVE -----
    counter = retrieve_counter_narrative(text)

    return predicted_span, counter, label_name


test_data = pd.read_csv("CN_Tamil_Test_without_CN.csv")



predicted_labels, predicted_spans,predicted_counters  = [],[],[]
for text in test_data["augmented_text"]:
    span, counter, label = predict_pipeline(text, LR_label)
    predicted_spans.append(span)
    predicted_counters.append(counter)
    predicted_labels.append(label)

test_data["entity_tokens"] = predicted_spans
test_data["counter_narrative"] = predicted_counters
test_data["label"] = predicted_labels

test_data.to_csv("Tamil_LR_predictions.csv", index=False)

print(" Tamil_LR_predictions.csv saved")


predicted_labels, predicted_spans,predicted_counters  = [],[],[]
for text in test_data["augmented_text"]:
    span, counter, label = predict_pipeline(text, LSVC_label)
    predicted_spans.append(span)
    predicted_counters.append(counter)
    predicted_labels.append(label)

test_data["entity_tokens"] = predicted_spans
test_data["counter_narrative"] = predicted_counters
test_data["label"] = predicted_labels

test_data.to_csv("Tamil_LSVC_predictions.csv", index=False)

print(" Tamil_LSVC_predictions.csv saved")


from sklearn.naive_bayes import MultinomialNB

mnb = MultinomialNB()
mnb.fit(X_label, y)


predicted_labels, predicted_spans,predicted_counters  = [],[],[]
for text in test_data["augmented_text"]:
    span, counter, label = predict_pipeline(text, mnb)
    predicted_spans.append(span)
    predicted_counters.append(counter)
    predicted_labels.append(label)

test_data["entity_tokens"] = predicted_spans
test_data["counter_narrative"] = predicted_counters
test_data["label"] = predicted_labels

test_data.to_csv("Tamil_MNB_predictions.csv", index=False)

print(" Tamil_MNB_predictions.csv saved")


