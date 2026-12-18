import os
import re
import json
from datetime import datetime

import streamlit as st

from core.rag_pipeline import PharmaRAG


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PharmaMind AI",
    page_icon="💊",
    layout="wide"
)


# =====================================================
# 2. DIRECTORIES
# =====================================================

UPLOAD_FOLDER = "uploads"
CHAT_FILE = "chat_history.json"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =====================================================
# 3. JSON STORAGE
# =====================================================

def load_json(filepath, default):

    if not os.path.exists(filepath):
        return default

    try:
        with open(filepath, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return default


def save_json(filepath, data):

    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# =====================================================
# 4. CHAT HISTORY FUNCTIONS
# =====================================================

def load_chat_history():

    data = load_json(CHAT_FILE, {})

    if isinstance(data, list):

        if data:

            chat_id = datetime.now().strftime(
                "%Y%m%d%H%M%S%f"
            )

            return {
                chat_id: {
                    "title": "Previous Conversation",
                    "messages": data
                }
            }

        return {}

    return data if isinstance(data, dict) else {}


def save_all_chats():

    save_json(
        CHAT_FILE,
        st.session_state.chat_sessions
    )


def create_new_chat():

    chat_id = datetime.now().strftime(
        "%Y%m%d%H%M%S%f"
    )

    st.session_state.chat_sessions[chat_id] = {
        "title": "New Conversation",
        "messages": []
    }

    st.session_state.active_chat = chat_id
    st.session_state.messages = []

    st.session_state.quiz = None
    st.session_state.quiz_result = None
    st.session_state.quiz_submitted = False

    st.session_state.delete_chat_id = None

    save_all_chats()


def save_current_chat():

    chat_id = st.session_state.active_chat

    if not chat_id:
        return

    if chat_id not in st.session_state.chat_sessions:
        return

    messages = st.session_state.messages

    if messages:

        first_question = next(
            (
                message["content"]
                for message in messages
                if message["role"] == "user"
            ),
            "New Conversation"
        )

        st.session_state.chat_sessions[chat_id]["title"] = (
            first_question[:35]
        )

    st.session_state.chat_sessions[chat_id]["messages"] = (
        messages
    )

    save_all_chats()


# =====================================================
# 5. SESSION STATE
# =====================================================

defaults = {
    "chat_sessions": None,
    "active_chat": None,
    "messages": [],
    "quiz": None,
    "quiz_result": None,
    "quiz_submitted": False,
    "visuals": {},
    "delete_chat_id": None,
    "rag": None,
    "indexed": False
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


if st.session_state.chat_sessions is None:

    st.session_state.chat_sessions = load_chat_history()


# =====================================================
# 6. INITIALIZE RAG
# =====================================================

if st.session_state.rag is None:

    try:

        with st.spinner(
            "Initializing PharmaMind AI... Please wait."
        ):

            st.session_state.rag = PharmaRAG()

    except Exception as error:

        st.error(
            f"PharmaMind AI initialization failed: {error}"
        )

        st.info(
            "Check your embedding model, API key, and terminal."
        )

        st.stop()


rag = st.session_state.rag


# =====================================================
# 7. INITIALIZE ACTIVE CHAT
# =====================================================

if not st.session_state.chat_sessions:

    create_new_chat()

elif st.session_state.active_chat not in st.session_state.chat_sessions:

    st.session_state.active_chat = next(
        reversed(st.session_state.chat_sessions)
    )

    st.session_state.messages = (
        st.session_state.chat_sessions[
            st.session_state.active_chat
        ].get("messages", [])
    )


# =====================================================
# 8. DATABASE STATUS
# =====================================================

try:

    indexed_count = rag.vector_store.collection.count()

    st.session_state.indexed = indexed_count > 0

except Exception as error:

    indexed_count = 0
    st.session_state.indexed = False


# =====================================================
# 9. QUIZ REQUEST DETECTION
# =====================================================

def detect_quiz_request(message):

    patterns = [

        r"(?:generate|create|make)\s+(?:me\s+)?(?:a\s+)?quiz\s+(?:about|on|for)\s+(.+)",

        r"quiz\s+me\s+(?:about|on)\s+(.+)",

        r"test\s+me\s+(?:about|on)\s+(.+)",

        r"give\s+me\s+(?:a\s+)?quiz\s+(?:about|on)\s+(.+)",

        r"quiz\s+(?:about|on)\s+(.+)"

    ]

    topic = None

    for pattern in patterns:

        match = re.search(
            pattern,
            message,
            re.IGNORECASE
        )

        if match:

            topic = match.group(1).strip()
            break

    if not topic:
        return None

    count_match = re.search(
        r"\b(5|10|15)\s+questions?\b",
        message,
        re.IGNORECASE
    )

    num_questions = (
        int(count_match.group(1))
        if count_match else 5
    )

    difficulty = "Medium"

    for level in ["Easy", "Medium", "Hard"]:

        if re.search(
            rf"\b{level}\b",
            message,
            re.IGNORECASE
        ):

            difficulty = level
            break

    topic = re.sub(
        r"\b(?:with\s+)?(?:5|10|15)\s+questions?\b",
        "",
        topic,
        flags=re.IGNORECASE
    )

    topic = re.sub(
        r"\b(?:easy|medium|hard)\b",
        "",
        topic,
        flags=re.IGNORECASE
    )

    topic = topic.strip(" .,!?")

    if not topic:
        return None

    return {
        "topic": topic,
        "num_questions": num_questions,
        "difficulty": difficulty
    }


# =====================================================
# 10. VISUAL REQUEST DETECTION
# =====================================================

def detect_visual_request(message):

    patterns = [

        r"(?:generate|create|draw|show)\s+(?:me\s+)?(?:an?\s+)?(?:visual|diagram|flowchart|illustration)\s+(?:of|about|for)\s+(.+)",

        r"(?:visualize|illustrate)\s+(.+)",

        r"(?:explain|show)\s+(.+)\s+(?:with|using)\s+(?:a\s+)?(?:diagram|visual|flowchart)"

    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            message,
            re.IGNORECASE
        )

        if match:

            return match.group(1).strip(" .,!?")

    return None


# =====================================================
# 11. VISUAL GENERATOR
# =====================================================

def generate_visual(topic):

    results = rag.retrieve(topic)

    context = ""

    if results and results.get("documents"):

        documents = results["documents"][0]
        metadata = results["metadatas"][0]

        for document, info in zip(documents, metadata):

            context += f"""

TEXTBOOK: {info.get('source', 'Unknown')}

PAGE: {info.get('page', 'Unknown')}

CONTENT:

{document}

-------------------------

"""

    if not context.strip():

        raise ValueError(
            "No relevant textbook information was found."
        )

    prompt = f"""

You are an expert pharmaceutical education
diagram designer.

Create an educational diagram about:

{topic}

Use the provided textbook information.

REQUIREMENTS:

1. Use Graphviz DOT syntax.
2. Create a directed graph.
3. Use clear and short labels.
4. Organize concepts logically.
5. Show relationships using arrows.
6. Include important stages and terminology.
7. Use beginner-friendly educational language.
8. Avoid unnecessary complexity.
9. Do not invent textbook information.

TEXTBOOK CONTEXT:

{context}

Return ONLY valid Graphviz DOT code.

"""

    response = rag.llm.invoke(prompt)

    content = response.content

    if isinstance(content, list):

        content = "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    dot_code = str(content).strip()

    dot_code = re.sub(
        r"^```(?:dot|graphviz)?\s*",
        "",
        dot_code
    )

    dot_code = re.sub(
        r"\s*```$",
        "",
        dot_code
    )

    if not dot_code.startswith("digraph"):

        raise ValueError(
            "The AI did not generate valid diagram code."
        )

    return dot_code


# =====================================================
# 12. MAIN HEADER
# =====================================================

st.title("💊 PharmaMind AI")

st.caption(
    "Your intelligent pharmacy learning assistant"
)

st.markdown(
    """
    Learn pharmaceutical science through
    AI explanations, textbook-based knowledge,
    interactive quizzes, and visual diagrams.
    """
)

st.divider()


# =====================================================
# 13. SIDEBAR
# =====================================================

with st.sidebar:

    st.header("📚 Knowledge Center")

    if st.session_state.indexed:

        st.success(
            f"Knowledge base ready: {indexed_count} chunks"
        )

    else:

        st.warning(
            "Upload and index textbooks to begin."
        )

    st.divider()

    # PDF UPLOADER

    uploaded_files = st.file_uploader(
        "Upload pharmacy textbooks",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader"
    )

    if st.button(
        "📥 Index Documents",
        use_container_width=True
    ):

        if uploaded_files:

            progress = st.progress(0)

            for index, uploaded_file in enumerate(uploaded_files):

                file_path = os.path.join(
                    UPLOAD_FOLDER,
                    uploaded_file.name
                )

                try:

                    with open(file_path, "wb") as file:

                        file.write(
                            uploaded_file.getvalue()
                        )

                    with st.spinner(
                        f"Indexing {uploaded_file.name}..."
                    ):

                        rag.ingest_pdf(file_path)

                    st.success(
                        f"Successfully indexed {uploaded_file.name}"
                    )

                except Exception as error:

                    st.error(
                        f"Indexing failed: {error}"
                    )

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            st.rerun()

        else:

            st.warning(
                "Please select a PDF first."
            )

    st.divider()

    # TEXTBOOK LIBRARY

    st.subheader("📖 Textbook Library")

    pdf_files = [
        file for file in os.listdir(UPLOAD_FOLDER)
        if file.lower().endswith(".pdf")
    ]

    if pdf_files:

        for pdf in pdf_files:
            st.write(f"📕 {pdf}")

    else:

        st.info("No textbooks uploaded yet.")

    st.divider()

    # =================================================
    # CHAT HISTORY — INSIDE SIDEBAR
    # =================================================

    st.subheader("💬 Your Conversations")

    if st.button(
        "➕ New Chat",
        use_container_width=True,
        key="new_chat_button"
    ):

        save_current_chat()
        create_new_chat()
        st.rerun()

    # DISPLAY CHATS

    for chat_id, chat in reversed(
        list(st.session_state.chat_sessions.items())
    ):

        col1, col2 = st.columns([4, 1])

        with col1:

            title = chat.get(
                "title",
                "New Conversation"
            )

            icon = (
                "📍"
                if chat_id == st.session_state.active_chat
                else "💬"
            )

            if st.button(
                f"{icon} {title}",
                key=f"history_{chat_id}",
                use_container_width=True
            ):

                save_current_chat()

                st.session_state.active_chat = chat_id

                st.session_state.messages = (
                    chat.get("messages", [])
                )

                st.session_state.quiz = None
                st.session_state.quiz_result = None
                st.session_state.quiz_submitted = False

                st.session_state.delete_chat_id = None

                st.rerun()

        with col2:

            if st.button(
                "🗑️",
                key=f"delete_{chat_id}",
                help="Delete conversation"
            ):

                st.session_state.delete_chat_id = chat_id
                st.rerun()

    # DELETE CONFIRMATION

    if st.session_state.delete_chat_id:

        chat_id = st.session_state.delete_chat_id

        st.warning(
            "Delete this conversation permanently?"
        )

        confirm_col, cancel_col = st.columns(2)

        with confirm_col:

            if st.button(
                "Yes, Delete",
                key="confirm_delete_chat",
                use_container_width=True
            ):

                st.session_state.chat_sessions.pop(
                    chat_id,
                    None
                )

                if st.session_state.active_chat == chat_id:

                    st.session_state.active_chat = None
                    st.session_state.messages = []

                    st.session_state.quiz = None
                    st.session_state.quiz_result = None
                    st.session_state.quiz_submitted = False

                st.session_state.delete_chat_id = None

                save_all_chats()

                if not st.session_state.chat_sessions:
                    create_new_chat()

                st.rerun()

        with cancel_col:

            if st.button(
                "Cancel",
                key="cancel_delete_chat",
                use_container_width=True
            ):

                st.session_state.delete_chat_id = None
                st.rerun()

    st.divider()

    st.caption(
        "Your conversations are automatically saved."
    )


# =====================================================
# 14. MAIN CHAT INTERFACE
# =====================================================

st.subheader("💬 Chat with PharmaMind AI")


# DISPLAY CHAT HISTORY

for index, message in enumerate(
    st.session_state.messages
):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # DISPLAY SAVED VISUAL

        if message.get("visual"):

            st.graphviz_chart(
                message["visual"],
                use_container_width=True
            )

        # GENERATE VISUAL FOR EXISTING ANSWER

        elif (
            message["role"] == "assistant"
            and message.get("visual_topic")
        ):

            if st.button(
                "🎨 Generate Visual Explanation",
                key=f"visual_button_{index}"
            ):

                with st.spinner(
                    "Creating educational diagram..."
                ):

                    try:

                        dot_code = generate_visual(
                            message["visual_topic"]
                        )

                        message["visual"] = dot_code

                        save_current_chat()
                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Visual generation failed: {error}"
                        )


# =====================================================
# 15. CHAT INPUT
# =====================================================

question = st.chat_input(
    "Ask a pharmacy question, request a quiz, or generate a diagram..."
)


if question:

    try:

        indexed_count = rag.vector_store.collection.count()

        st.session_state.indexed = indexed_count > 0

    except Exception as error:

        st.error(f"Database error: {error}")
        st.stop()

    if not st.session_state.indexed:

        st.warning(
            "Please upload and index pharmacy textbooks first."
        )

    else:

        # SAVE USER MESSAGE

        user_message = {
            "role": "user",
            "content": question
        }

        st.session_state.messages.append(user_message)

        save_current_chat()

        with st.chat_message("user"):
            st.markdown(question)

        # DETECT REQUEST TYPE

        quiz_request = detect_quiz_request(question)

        visual_topic = detect_visual_request(question)

        # =================================================
        # 16. QUIZ GENERATION
        # =================================================

        if quiz_request:

            topic = quiz_request["topic"]

            with st.chat_message("assistant"):

                with st.spinner(
                    f"Generating quiz about {topic}..."
                ):

                    try:

                        quiz = rag.generate_quiz(
                            topic=topic,
                            num_questions=quiz_request["num_questions"],
                            difficulty=quiz_request["difficulty"]
                        )

                        quiz["topic"] = topic

                        quiz["difficulty"] = (
                            quiz_request["difficulty"]
                        )

                        st.session_state.quiz = quiz

                        st.session_state.quiz_result = None

                        st.session_state.quiz_submitted = False

                        response_message = (
                            f"🧠 Your "
                            f"{quiz_request['difficulty'].lower()} "
                            f"quiz about **{topic}** is ready! "
                            f"Answer the questions below."
                        )

                        st.markdown(response_message)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response_message
                        })

                        save_current_chat()

                    except Exception as error:

                        st.error(
                            f"Quiz generation failed: {error}"
                        )

        # =================================================
        # 17. DIRECT VISUAL GENERATION
        # =================================================

        elif visual_topic:

            with st.chat_message("assistant"):

                with st.spinner(
                    f"Creating visual explanation of {visual_topic}..."
                ):

                    try:

                        dot_code = generate_visual(
                            visual_topic
                        )

                        st.markdown(
                            f"### 🎨 Visual Explanation: {visual_topic}"
                        )

                        st.graphviz_chart(
                            dot_code,
                            use_container_width=True
                        )

                        response_message = (
                            f"🎨 Visual explanation of "
                            f"**{visual_topic}** generated."
                        )

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response_message,
                            "visual": dot_code
                        })

                        save_current_chat()

                    except Exception as error:

                        st.error(
                            f"Visual generation failed: {error}"
                        )

        # =================================================
        # 18. NORMAL RAG CHAT
        # =================================================

        else:

            with st.chat_message("assistant"):

                with st.spinner(
                    "🧠 PharmaMind AI is thinking..."
                ):

                    try:

                        answer = rag.ask(question)

                        st.markdown(answer)

                        response_message = {
                            "role": "assistant",
                            "content": answer,
                            "visual_topic": question
                        }

                        st.session_state.messages.append(
                            response_message
                        )

                        save_current_chat()

                    except Exception as error:

                        st.error(
                            f"Something went wrong: {error}"
                        )


# =====================================================
# 19. INTERACTIVE QUIZ INTERFACE
# =====================================================

if st.session_state.quiz is not None:

    st.divider()

    quiz = st.session_state.quiz

    st.header(
        f"🧠 Quiz: {quiz.get('topic', 'Pharmacy')}"
    )

    st.caption(
        f"Difficulty: {quiz.get('difficulty', 'Medium')} "
        f"| Questions: {len(quiz['questions'])}"
    )

    # QUIZ FORM

    if not st.session_state.quiz_submitted:

        with st.form("pharmacy_quiz_form"):

            user_answers = {}

            for i, q in enumerate(quiz["questions"]):

                st.subheader(
                    f"Question {i + 1}"
                )

                st.write(q["question"])

                answer = st.radio(
                    "Choose your answer:",
                    options=list(q["options"].keys()),

                    format_func=lambda x, options=q["options"]: (
                        f"{x}. {options[x]}"
                    ),

                    key=f"quiz_answer_{st.session_state.active_chat}_{i}",

                    index=None
                )

                user_answers[i] = answer

                st.divider()

            submitted = st.form_submit_button(
                "✅ Submit My Answers",
                use_container_width=True
            )

        if submitted:

            if any(
                answer is None
                for answer in user_answers.values()
            ):

                st.warning(
                    "Please answer all questions."
                )

            else:

                score = sum(
                    user_answers[i] == q["correct_answer"]
                    for i, q in enumerate(quiz["questions"])
                )

                total = len(quiz["questions"])

                percentage = (
                    score / total
                ) * 100

                st.session_state.quiz_result = {
                    "score": score,
                    "total": total,
                    "percentage": percentage,
                    "answers": user_answers
                }

                st.session_state.quiz_submitted = True

                st.rerun()

    # QUIZ RESULTS

    result = st.session_state.quiz_result

    if result:

        st.divider()

        st.header("🏆 Your Quiz Result")

        st.metric(
            "Your Score",
            f"{result['score']}/{result['total']}"
        )

        st.progress(
            result["percentage"] / 100
        )

        st.write(
            f"You scored **{result['percentage']:.1f}%**."
        )

        for i, q in enumerate(quiz["questions"]):

            user_answer = result["answers"][i]

            correct_answer = q["correct_answer"]

            st.subheader(
                f"Question {i + 1}"
            )

            if user_answer == correct_answer:

                st.success("Correct! 🎉")

            else:

                st.error(
                    f"Your answer: {user_answer}"
                )

                st.info(
                    f"Correct answer: {correct_answer}. "
                    f"{q['options'][correct_answer]}"
                )

            st.write(
                f"**Explanation:** {q['explanation']}"
            )

            st.divider()

    # CLOSE QUIZ

    if st.button(
        "❌ Close Quiz",
        use_container_width=True
    ):

        st.session_state.quiz = None
        st.session_state.quiz_result = None
        st.session_state.quiz_submitted = False

        st.rerun()


# =====================================================
# 20. FOOTER
# =====================================================

st.divider()

st.caption(
    "💊 PharmaMind AI | Intelligent Pharmacy Learning Assistant"
)