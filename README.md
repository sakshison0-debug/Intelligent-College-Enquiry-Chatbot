
# Intelligent College Enquiry Chatbot

An NLP-based chatbot that helps students get information about colleges, admissions, courses, fees, placements and location.

## Project Overview

The Intelligent College Enquiry Chatbot uses Natural Language Processing (NLP) and TF-IDF to understand student questions and retrieve relevant answers from a college FAQ dataset.

Currently, it supports:
- Indore Institute of Science and Technology (IIST)
- Shri Govindram Seksaria Institute of Technology and Science (SGSITS)

## Features

- College selection
- NLP-based question matching
- TF-IDF and cosine similarity
- Suggested questions
- Chat history
- Download chat history
- Admin login with password protection
- Admin dashboard with statistics
- Add, edit and delete FAQs
- Automatic model retraining

## Technologies Used

- Python
- Natural Language Processing (NLP)
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- NLTK
- Streamlit
- JSON
- Pandas

## Project Structure

```text
Intelligent_College_Enquiry_Chatbot/
│
├── app.py
├── chatbot.py
├── preprocessing.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── college_data.json
│
└── model/
    └── chatbot_model.pkl
```

## Installation and Setup

1. Clone the repository.

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Open the project folder.

```bash
cd Intelligent_College_Enquiry_Chatbot
```

3. Install the required packages.

```bash
pip install -r requirements.txt
```

4. Configure the admin password in:

`.streamlit/secrets.toml`

```toml
ADMIN_PASSWORD = "your-strong-password"
```

5. Train the chatbot model.

```bash
python train_model.py
```

6. Run the Streamlit application.

```bash
python -m streamlit run app.py
```

## How It Works

1. Student selects a college.
2. Student enters a question.
3. The question is preprocessed.
4. TF-IDF converts text into numerical vectors.
5. Cosine similarity finds the most relevant FAQ.
6. The chatbot displays the corresponding answer.

## Disclaimer

This project is an academic prototype. The FAQ dataset contains sample information. Students should verify important details such as admission, fees and placements with the respective college's official sources.

## Developed By

- Sakshi Soni
- Purti Patel
- Rishabh Patidar
