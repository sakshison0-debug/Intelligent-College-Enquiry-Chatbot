
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class CollegeRAG:

    def __init__(self):

        self.base_dir = Path(__file__).resolve().parent
        self.data_file = self.base_dir / "dataset" / "college_data.json"

        # Load embedding model
        self.embedding_model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        # Load college FAQ data
        with open(self.data_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.records = []

        for college in data["colleges"]:

            for faq in college["faqs"]:

                text = (
                    f"College: {college['name']}\n"
                    f"Question: {faq['question']}\n"
                    f"Keywords: {', '.join(faq.get('keywords', []))}\n"
                    f"Answer: {faq['answer']}"
                )

                self.records.append({
                    "college": college["short_name"],
                    "category": faq["category"],
                    "question": faq["question"],
                    "answer": faq["answer"],
                    "text": text
                })

        # Generate embeddings
        texts = [record["text"] for record in self.records]

        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings = np.asarray(embeddings, dtype="float32")

        # Create FAISS index
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def retrieve_context(self, question, selected_college, top_k=3):

        question_embedding = self.embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        question_embedding = np.asarray(
            question_embedding,
            dtype="float32"
        )

        scores, indices = self.index.search(
            question_embedding,
            len(self.records)
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            record = self.records[index]

            if record["college"] != selected_college:
                continue

            results.append({
                "question": record["question"],
                "answer": record["answer"],
                "category": record["category"],
                "score": float(score)
            })

            if len(results) >= top_k:
                break

        return results
