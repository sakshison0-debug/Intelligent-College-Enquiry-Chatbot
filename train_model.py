
import json
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from preprocessing import preprocess_text


# Load college dataset
with open("dataset/college_data.json", "r", encoding="utf-8") as file:
    data = json.load(file)


training_questions = []
training_records = []


# Prepare training data
for college in data["colleges"]:

    for faq in college["faqs"]:

        record = {
            "college": college["name"],
            "short_name": college["short_name"],
            "category": faq["category"],
            "question": faq["question"],
            "answer": faq["answer"]
        }

        # Add original FAQ question
        training_questions.append(
            preprocess_text(faq["question"])
        )
        training_records.append(record)

        # Add keywords with the same corresponding record
        for keyword in faq.get("keywords", []):

            training_questions.append(
                preprocess_text(keyword)
            )

            training_records.append(record)


# Train TF-IDF model
vectorizer = TfidfVectorizer(ngram_range=(1, 2))

tfidf_matrix = vectorizer.fit_transform(training_questions)


# Create model folder
os.makedirs("model", exist_ok=True)


# Save model and records
model_data = {
    "vectorizer": vectorizer,
    "tfidf_matrix": tfidf_matrix,
    "records": training_records
}

with open("model/chatbot_model.pkl", "wb") as file:
    pickle.dump(model_data, file)


print("Chatbot model trained successfully!")
print("Total colleges:", len(data["colleges"]))
print("Total FAQs:", sum(len(c["faqs"]) for c in data["colleges"]))
print("Total training questions:", len(training_questions))
print("Total training records:", len(training_records))
