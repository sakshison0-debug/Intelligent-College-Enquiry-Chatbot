
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import preprocess_text


class CollegeChatbot:

    def __init__(self):

        with open("model/chatbot_model.pkl", "rb") as file:
            model_data = pickle.load(file)

        self.vectorizer = model_data["vectorizer"]
        self.tfidf_matrix = model_data["tfidf_matrix"]
        self.records = model_data["records"]

    def get_response(self, user_question, selected_college):

        message = user_question.lower().strip()

        # Handle greetings
        greetings = [
            "hi", "hello", "hey", "good morning",
            "good afternoon", "good evening"
        ]

        if message in greetings:
            return {
                "answer": "Hello! Welcome to Intelligent College Enquiry Chatbot. How can I help you today?",
                "similarity": 100,
                "category": "greeting"
            }

        # Handle thank you messages
        thanks = [
            "thanks", "thank you", "thankyou",
            "thanks a lot"
        ]

        if message in thanks:
            return {
                "answer": "You're welcome! Feel free to ask more college-related questions.",
                "similarity": 100,
                "category": "general"
            }

        # Handle goodbye messages
        goodbye = ["bye", "goodbye", "see you"]

        if message in goodbye:
            return {
                "answer": "Goodbye! Thank you for using our College Enquiry Chatbot.",
                "similarity": 100,
                "category": "general"
            }

        # Preprocess question
        processed_question = preprocess_text(user_question)

        if not processed_question.strip():
            return {
                "answer": "Please enter a valid question.",
                "similarity": 0,
                "category": "general"
            }

        # Convert question into TF-IDF vector
        question_vector = self.vectorizer.transform(
            [processed_question]
        )

        # Calculate cosine similarity
        similarity_scores = cosine_similarity(
            question_vector,
            self.tfidf_matrix
        )[0]

        best_score = -1
        best_record = None

        # Find best matching answer
        for index, record in enumerate(self.records):

            if record["short_name"] == selected_college:

                score = similarity_scores[index]

                if score > best_score:
                    best_score = score
                    best_record = record

        # Handle unknown questions
        if best_record is None or best_score < 0.20:

            return {
                "answer": (
                    "Sorry, I couldn't find an answer to your question. "
                    "Please ask something related to college admission, "
                    "courses, fees, placements or location. "
                    "You can also select a suggested question."
                ),
                "similarity": round(max(best_score, 0) * 100, 2),
                "category": "general"
            }

        # Return matched answer
        return {
            "answer": best_record["answer"],
            "similarity": round(best_score * 100, 2),
            "category": best_record["category"]
        }
