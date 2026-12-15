
import os
import streamlit as st
from groq import Groq


class CollegeLLM:

    def __init__(self):

        api_key = None

        # Get API key from Streamlit secrets
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found.")

        self.client = Groq(api_key=api_key)

        self.model = "openai/gpt-oss-120b"

    def generate_answer(self, question, context, college_name):

        if not context:
            context = "No verified college information was found."

        prompt = f"""
You are an intelligent college enquiry assistant.

Selected college: {college_name}

Retrieved college information:
{context}

Student's question:
{question}

Instructions:
1. Answer in simple, friendly language.
2. Use the retrieved information for college-specific facts.
3. Never invent fees, admission dates, placement statistics,
   contact details or other college information.
4. If the retrieved information does not contain the answer,
   clearly say that the information is not available.
5. Do not present guesses as facts.
6. Keep the answer concise and helpful.

Provide the answer:
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content
