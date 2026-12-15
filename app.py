
import streamlit as st
import json
import pandas as pd
import hmac
from pathlib import Path

from chatbot import CollegeChatbot


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Intelligent College Enquiry Chatbot",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset" / "college_data.json"


# --------------------------------
# DATA FUNCTIONS
# --------------------------------

def load_college_data():
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_college_data(data):
    with open(DATA_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


# --------------------------------
# CHATBOT MODEL FUNCTIONS
# --------------------------------

@st.cache_resource
def load_chatbot():
    return CollegeChatbot()


def update_model():
    load_chatbot.clear()
    st.success("College knowledge base updated successfully!")
    st.rerun()


# --------------------------------
# ADMIN AUTHENTICATION
# --------------------------------

if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False

try:
    ADMIN_PASSWORD = st.secrets["ADMIN_PASSWORD"]
except Exception:
    ADMIN_PASSWORD = ""


# --------------------------------
# LOAD DATA
# --------------------------------

college_data = load_college_data()
colleges = college_data["colleges"]


# --------------------------------
# ADMIN LOGIN
# --------------------------------

with st.sidebar:

    st.header("🔐 Admin Login")

    if not ADMIN_PASSWORD:

        st.warning(
            "Admin password is not configured. "
            "Set ADMIN_PASSWORD in Streamlit secrets."
        )

    elif not st.session_state.admin_authenticated:

        with st.form("admin_login_form"):

            entered_password = st.text_input(
                "Enter Admin Password",
                type="password"
            )

            login_submit = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if login_submit:

            if hmac.compare_digest(
                entered_password,
                ADMIN_PASSWORD
            ):

                st.session_state.admin_authenticated = True
                st.success("Login successful!")
                st.rerun()

            else:
                st.error("Incorrect password!")

    else:

        st.success("Admin logged in.")

        if st.button("Logout", use_container_width=True):

            st.session_state.admin_authenticated = False
            st.rerun()


# --------------------------------
# APPLICATION HEADER
# --------------------------------

st.title("🎓 Intelligent College Enquiry Chatbot")

st.write(
    "An AI and NLP based chatbot for answering "
    "college-related enquiries."
)

st.caption(
    "Ask questions about admissions, courses, fees, placements and more."
)

st.divider()


# --------------------------------
# COLLEGE SELECTION
# --------------------------------

college_names = {
    college["name"]: college["short_name"]
    for college in colleges
}

selected_name = st.selectbox(
    "Select Your College",
    list(college_names.keys())
)

selected_college = college_names[selected_name]

selected_data = next(
    college for college in colleges
    if college["short_name"] == selected_college
)

st.info(f"Selected College: {selected_name}")


# --------------------------------
# ADMIN DASHBOARD
# --------------------------------

if st.session_state.admin_authenticated:

    with st.expander("📊 Admin Dashboard"):

        st.subheader("College Statistics")

        total_colleges = len(colleges)

        total_faqs = sum(
            len(college["faqs"])
            for college in colleges
        )

        total_categories = len(set(
            faq["category"]
            for college in colleges
            for faq in college["faqs"]
        ))

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Colleges", total_colleges)
        col2.metric("Total FAQs", total_faqs)
        col3.metric("Total Categories", total_categories)

        st.divider()

        st.subheader("🏫 College-wise FAQ Count")

        college_faq_counts = {
            college["short_name"]: len(college["faqs"])
            for college in colleges
        }

        college_df = pd.DataFrame(
            list(college_faq_counts.items()),
            columns=["College", "Total FAQs"]
        ).set_index("College")

        st.bar_chart(college_df)

        st.divider()

        st.subheader("📚 Category-wise FAQ Count")

        category_counts = {}

        for college in colleges:
            for faq in college["faqs"]:

                category = faq["category"]

                category_counts[category] = (
                    category_counts.get(category, 0) + 1
                )

        category_df = pd.DataFrame(
            list(category_counts.items()),
            columns=["Category", "Total FAQs"]
        ).set_index("Category")

        st.bar_chart(category_df)


# --------------------------------
# LOAD CHATBOT
# --------------------------------

chatbot = load_chatbot()


# --------------------------------
# SESSION STATE
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_college" not in st.session_state:
    st.session_state.current_college = selected_college

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# RESET CHAT WHEN COLLEGE CHANGES

if st.session_state.current_college != selected_college:

    st.session_state.messages = []
    st.session_state.current_college = selected_college
    st.session_state.pending_question = None


# --------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if "similarity" in message:

            st.caption(
                f"Relevance score: {message['similarity']}%"
            )


# --------------------------------
# SUGGESTED QUESTIONS
# --------------------------------

st.subheader("💡 Suggested Questions")

st.write("Click any question to get an instant answer.")

questions = selected_data["faqs"]

for i in range(0, len(questions), 2):

    col1, col2 = st.columns(2)

    with col1:

        question = questions[i]["question"]

        if st.button(
            question,
            key=f"suggest_{selected_college}_{i}",
            use_container_width=True
        ):

            st.session_state.pending_question = question
            st.rerun()

    if i + 1 < len(questions):

        with col2:

            question = questions[i + 1]["question"]

            if st.button(
                question,
                key=f"suggest_{selected_college}_{i+1}",
                use_container_width=True
            ):

                st.session_state.pending_question = question
                st.rerun()


# --------------------------------
# CHAT INPUT
# --------------------------------

typed_question = st.chat_input(
    "Ask anything about admission, courses, fees or placements..."
)

user_question = (
    st.session_state.pending_question or typed_question
)

st.session_state.pending_question = None


# --------------------------------
# CHATBOT RESPONSE
# --------------------------------

if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching college information and generating answer..."
        ):

            try:
                result = chatbot.get_response(
                    user_question,
                    selected_college
                )

                answer = result["answer"]
                similarity = result["similarity"]

            except Exception:
                answer = (
                    "Sorry, I could not generate a response right now. "
                    "Please check the Groq API configuration and internet "
                    "connection, then try again."
                )

                similarity = 0

        st.write(answer)

        st.caption(
            f"Relevance score: {similarity}%"
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "similarity": similarity
    })


# --------------------------------
# SIDEBAR INFORMATION
# --------------------------------

with st.sidebar:

    st.divider()

    st.header("🎓 About Chatbot")

    st.write(
        "This chatbot uses Natural Language Processing "
        "and Machine Learning to answer college enquiries."
    )

    st.divider()

    st.subheader("Available Categories")

    categories = [
        "Admissions",
        "Courses",
        "Fees",
        "Placements",
        "Location"
    ]

    for category in categories:
        st.write("•", category)

    st.divider()

    # CLEAR CHAT

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    # DOWNLOAD CHAT HISTORY

    st.subheader("📥 Chat History")

    chat_text = ""

    for message in st.session_state.messages:

        if message["role"] == "user":

            chat_text += (
                "You: " + message["content"] + "\n\n"
            )

        else:

            chat_text += (
                "Chatbot: " + message["content"] + "\n\n"
            )

    st.download_button(
        label="Download Chat History",
        data=chat_text,
        file_name="college_chat_history.txt",
        mime="text/plain",
        use_container_width=True,
        disabled=len(st.session_state.messages) == 0
    )

    st.divider()


# --------------------------------
# ADMIN PANEL
# --------------------------------

if st.session_state.admin_authenticated:

    with st.sidebar:

        with st.expander("⚙️ Admin Panel"):

            # ADD FAQ

            st.subheader("➕ Add New FAQ")

            with st.form("add_faq_form"):

                add_college = st.selectbox(
                    "Select College",
                    [c["short_name"] for c in colleges],
                    key="add_college"
                )

                add_category = st.selectbox(
                    "Select Category",
                    [
                        "admission",
                        "courses",
                        "fees",
                        "placement",
                        "location",
                        "other"
                    ],
                    key="add_category"
                )

                add_question = st.text_input(
                    "Enter Question",
                    key="add_question"
                )

                add_keywords = st.text_input(
                    "Enter Keywords (comma separated)",
                    key="add_keywords"
                )

                add_answer = st.text_area(
                    "Enter Answer",
                    key="add_answer"
                )

                add_submit = st.form_submit_button(
                    "➕ Add FAQ",
                    use_container_width=True
                )

            if add_submit:

                target = next(
                    c for c in college_data["colleges"]
                    if c["short_name"] == add_college
                )

                duplicate = any(
                    f["question"].strip().lower()
                    == add_question.strip().lower()
                    for f in target["faqs"]
                )

                if not add_question.strip() or not add_answer.strip():

                    st.error("Please enter question and answer.")

                elif not add_keywords.strip():

                    st.error("Please enter keywords.")

                elif duplicate:

                    st.warning("This question already exists.")

                else:

                    target["faqs"].append({
                        "category": add_category,
                        "question": add_question.strip(),
                        "keywords": [
                            word.strip()
                            for word in add_keywords.split(",")
                            if word.strip()
                        ],
                        "answer": add_answer.strip()
                    })

                    save_college_data(college_data)
                    update_model()

            st.divider()

            # EDIT FAQ

            st.subheader("✏️ Edit Existing FAQ")

            edit_college = st.selectbox(
                "Choose College to Edit",
                [c["short_name"] for c in colleges],
                key="edit_college"
            )

            edit_target = next(
                c for c in college_data["colleges"]
                if c["short_name"] == edit_college
            )

            edit_faqs = edit_target["faqs"]

            if edit_faqs:

                edit_index = st.selectbox(
                    "Select FAQ to Edit",
                    range(len(edit_faqs)),
                    format_func=lambda i: edit_faqs[i]["question"],
                    key="edit_faq_index"
                )

                old_faq = edit_faqs[edit_index]

                allowed_categories = [
                    "admission",
                    "courses",
                    "fees",
                    "placement",
                    "location",
                    "other"
                ]

                with st.form("edit_faq_form"):

                    updated_category = st.selectbox(
                        "Category",
                        allowed_categories,
                        index=(
                            allowed_categories.index(old_faq["category"])
                            if old_faq["category"] in allowed_categories
                            else 5
                        )
                    )

                    updated_question = st.text_input(
                        "Question",
                        value=old_faq["question"]
                    )

                    updated_keywords = st.text_input(
                        "Keywords",
                        value=", ".join(old_faq["keywords"])
                    )

                    updated_answer = st.text_area(
                        "Answer",
                        value=old_faq["answer"]
                    )

                    edit_submit = st.form_submit_button(
                        "💾 Save Changes",
                        use_container_width=True
                    )

                if edit_submit:

                    duplicate = any(
                        faq["question"].strip().lower()
                        == updated_question.strip().lower()
                        for index, faq in enumerate(edit_faqs)
                        if index != edit_index
                    )

                    if not updated_question.strip() or not updated_answer.strip():

                        st.error("Question and answer cannot be empty.")

                    elif not updated_keywords.strip():

                        st.error("Please enter keywords.")

                    elif duplicate:

                        st.warning("Another FAQ already has this question.")

                    else:

                        edit_target["faqs"][edit_index] = {
                            "category": updated_category,
                            "question": updated_question.strip(),
                            "keywords": [
                                word.strip()
                                for word in updated_keywords.split(",")
                                if word.strip()
                            ],
                            "answer": updated_answer.strip()
                        }

                        save_college_data(college_data)
                        update_model()

            else:

                st.info("No FAQs available to edit.")

            st.divider()

            # DELETE FAQ

            st.subheader("🗑️ Delete Existing FAQ")

            delete_college = st.selectbox(
                "Choose College to Delete From",
                [c["short_name"] for c in colleges],
                key="delete_college"
            )

            delete_target = next(
                c for c in college_data["colleges"]
                if c["short_name"] == delete_college
            )

            delete_faqs = delete_target["faqs"]

            if delete_faqs:

                delete_index = st.selectbox(
                    "Select FAQ to Delete",
                    range(len(delete_faqs)),
                    format_func=lambda i: delete_faqs[i]["question"],
                    key="delete_faq_index"
                )

                st.warning(
                    "The selected FAQ will be permanently deleted."
                )

                with st.form("delete_faq_form"):

                    confirm_delete = st.checkbox(
                        "I confirm that I want to delete this FAQ."
                    )

                    delete_submit = st.form_submit_button(
                        "🗑️ Delete FAQ",
                        use_container_width=True
                    )

                if delete_submit:

                    if confirm_delete:

                        removed_question = delete_faqs[delete_index]["question"]

                        delete_target["faqs"].pop(delete_index)

                        save_college_data(college_data)

                        st.success(
                            f"FAQ deleted: {removed_question}"
                        )

                        update_model()

                    else:

                        st.error("Please confirm before deleting.")

            else:

                st.info("No FAQs available to delete.")

else:

    with st.sidebar:
        st.info("Admin login is required to access FAQ management.")


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "Intelligent College Enquiry Chatbot | AIML Project"
)
