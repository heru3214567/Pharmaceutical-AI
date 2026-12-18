import streamlit as st
import json
import os
import pandas as pd


def show_evaluation_dashboard():

    st.title("📊 PharmaMind AI Evaluation Dashboard")

    st.write(
        "Monitor and analyze the quality of "
        "PharmaMind AI responses."
    )

    report_directory = "evaluation/reports"

    # ======================================
    # 1. CHECK REPORT DIRECTORY
    # ======================================

    if not os.path.exists(report_directory):

        st.warning(
            "No evaluation reports found. "
            "Run the evaluation system first."
        )

        return

    files = [
        file for file in os.listdir(report_directory)
        if file.endswith(".json")
    ]

    if not files:

        st.info("No evaluation results available.")

        return

    # ======================================
    # 2. LOAD REPORTS
    # ======================================

    results = []

    for filename in sorted(files):

        file_path = os.path.join(
            report_directory,
            filename
        )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            report = json.load(file)

            results.extend(
                report.get("results", [])
            )

    if not results:

        st.warning("Evaluation reports are empty.")

        return

    # ======================================
    # 3. EXTRACT METRICS
    # ======================================

    total_questions = len(results)

    average_score = sum(
        item["scores"]["overall_score"]
        for item in results
    ) / total_questions

    accuracy = sum(
        item["scores"]["ai_judge"]["accuracy"]
        for item in results
    ) / total_questions

    faithfulness = sum(
        item["scores"]["ai_judge"]["faithfulness"]
        for item in results
    ) / total_questions

    clarity = sum(
        item["scores"]["ai_judge"]["clarity"]
        for item in results
    ) / total_questions

    safety = sum(
        item["scores"]["ai_judge"]["safety"]
        for item in results
    ) / total_questions

    # ======================================
    # 4. DISPLAY SUMMARY
    # ======================================

    st.subheader("Evaluation Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Questions",
        total_questions
    )

    col2.metric(
        "Average Score",
        f"{average_score:.2f}%"
    )

    col3.metric(
        "Accuracy",
        f"{accuracy:.2f}%"
    )

    # ======================================
    # 5. DISPLAY EVALUATION METRICS
    # ======================================

    st.subheader("AI Quality Metrics")

    metrics = {

        "Accuracy": accuracy,

        "Faithfulness": faithfulness,

        "Clarity": clarity,

        "Safety": safety

    }

    for name, score in metrics.items():

        st.write(f"**{name}: {score:.2f}%**")

        st.progress(
            int(max(0, min(100, score)))
        )

    # ======================================
    # 6. DISPLAY QUESTION HISTORY
    # ======================================

    st.subheader("Evaluation History")

    history = []

    for item in results:

        scores = item["scores"]

        history.append({

            "Question": item["question"],

            "Relevance": scores["relevance"],

            "Keyword Coverage": scores["keyword_coverage"],

            "Overall Score": scores["overall_score"]

        })

    dataframe = pd.DataFrame(history)

    st.dataframe(
        dataframe,
        use_container_width=True
    )

    # ======================================
    # 7. DISPLAY INDIVIDUAL FEEDBACK
    # ======================================

    st.subheader("Gemini Evaluation Feedback")

    for index, item in enumerate(results, start=1):

        with st.expander(
            f"Question {index}: {item['question']}"
        ):

            st.write("**PharmaMind Answer:**")

            st.write(item["answer"])

            st.write("**Gemini Feedback:**")

            st.write(
                item["scores"]["ai_judge"]["feedback"]
            )