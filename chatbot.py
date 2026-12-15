
from rag import CollegeRAG
from llm import CollegeLLM


class CollegeChatbot:

    def __init__(self):

        self.rag = CollegeRAG()
        self.llm = CollegeLLM()

        self.college_names = {
            "IIST": "Indore Institute of Science and Technology",
            "SGSITS": "Shri Govindram Seksaria Institute of Technology and Science"
        }

    def get_response(self, user_question, selected_college):

        message = user_question.lower().strip()

        # Greeting responses
        greetings = [
            "hi", "hello", "hey",
            "good morning", "good afternoon",
            "good evening"
        ]

        if message in greetings:
            return {
                "answer": (
                    "Hello! Welcome to Intelligent College Enquiry "
                    "Chatbot. How can I help you today?"
                ),
                "similarity": 100,
                "category": "greeting"
            }

        # Thank you responses
        thanks = [
            "thanks", "thank you",
            "thankyou", "thanks a lot"
        ]

        if message in thanks:
            return {
                "answer": (
                    "You're welcome! Feel free to ask "
                    "more college-related questions."
                ),
                "similarity": 100,
                "category": "general"
            }

        # Goodbye responses
        goodbye = ["bye", "goodbye", "see you"]

        if message in goodbye:
            return {
                "answer": (
                    "Goodbye! Thank you for using "
                    "our College Enquiry Chatbot."
                ),
                "similarity": 100,
                "category": "general"
            }

        # Validate question
        if not message:
            return {
                "answer": "Please enter a valid question.",
                "similarity": 0,
                "category": "general"
            }

        # Retrieve relevant college information using RAG
        retrieved_results = self.rag.retrieve_context(
            user_question,
            selected_college,
            top_k=3
        )

        # Keep sufficiently relevant results
        relevant_results = [
            result for result in retrieved_results
            if result["score"] >= 0.25
        ]

        # Prepare context for Groq LLM
        context = "\n\n".join([
            f"Question: {result['question']}\n"
            f"Answer: {result['answer']}"
            for result in relevant_results
        ])

        # Get selected college name
        college_name = self.college_names.get(
            selected_college,
            selected_college
        )

        # Generate natural language answer using Groq
        answer = self.llm.generate_answer(
            user_question,
            context,
            college_name
        )

        # Calculate similarity score
        similarity = 0

        if relevant_results:
            similarity = round(
                max(result["score"] for result in relevant_results) * 100,
                2
            )

        # Determine category
        category = (
            relevant_results[0]["category"]
            if relevant_results
            else "general"
        )

        return {
            "answer": answer,
            "similarity": similarity,
            "category": category
        }
