import streamlit as st
import joblib
import pandas as pd
from textblob import TextBlob
from datetime import datetime
import os

# Load ML model
model, vectorizer = joblib.load("career_model.pkl")

# ---------------- LOGIN SYSTEM ---------------- #

def check_login(username, password):
    try:
        users = pd.read_csv("users.csv")

        users["username"] = users["username"].astype(str).str.strip()
        users["password"] = users["password"].astype(str).str.strip()

        username = str(username).strip()
        password = str(password).strip()

        user = users[
            (users["username"] == username) &
            (users["password"] == password)
        ]

        return not user.empty

    except Exception as e:
        st.error(f"Login file error: {e}")
        return False


# ---------------- SOLUTION GENERATOR ---------------- #

def generate_solution(reason):

    solutions_dict = {

        "Parents Pressure": {
            "suggestion": "Have a calm and respectful discussion with your parents.",
            "solutions": [
                "Understand why they prefer that career.",
                "Research your preferred field deeply.",
                "Show real success examples.",
                "Create a backup career plan.",
                "Seek advice from a mentor."
            ]
        },

        "Passion Confusion": {
            "suggestion": "Explore different career paths before deciding.",
            "solutions": [
                "Take short online courses.",
                "Try internships.",
                "List your strengths and interests.",
                "Talk to professionals.",
                "Do 30-day skill experiments."
            ]
        },

        "Self Doubt": {
            "suggestion": "Build confidence step by step.",
            "solutions": [
                "Start small beginner projects.",
                "Practice daily for 1 hour.",
                "Avoid comparing yourself to others.",
                "Track weekly progress.",
                "Celebrate small achievements."
            ]
        },

        "Motivation": {
            "suggestion": "Turn motivation into action.",
            "solutions": [
                "Set clear 3-month goals.",
                "Break goals into weekly tasks.",
                "Follow a daily routine.",
                "Track your progress.",
                "Reward yourself after milestones."
            ]
        },

        "Confidence": {
            "suggestion": "Strengthen your professional growth.",
            "solutions": [
                "Build strong portfolio projects.",
                "Improve communication skills.",
                "Practice interviews.",
                "Network on LinkedIn.",
                "Keep learning consistently."
            ]
        }
    }

    return solutions_dict.get(reason, {
        "suggestion": "Keep improving yourself.",
        "solutions": ["Stay consistent and focused."]
    })


# ---------------- SESSION STATE ---------------- #

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


# ---------------- LOGIN PAGE ---------------- #

if not st.session_state.logged_in:

    st.title("🔐 Career AI Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):

        if check_login(username, password):
            st.session_state.logged_in = True
            st.session_state.username = username.strip()
            st.success("Login Successful!")
            st.rerun()
        else:
            st.error("Invalid credentials")


# ---------------- MAIN APP ---------------- #

else:

    st.title("🧠 Career Emotion & Reason Analyzer")
    st.write(f"Welcome, **{st.session_state.username}** 👋")

    user_input = st.text_area("Describe your career thoughts:")

    if st.button("Analyze"):

        if user_input.strip() == "":
            st.warning("Please enter some text.")
        else:
            text_vec = vectorizer.transform([user_input])

            prediction = model.predict(text_vec)[0]
            confidence = max(model.predict_proba(text_vec)[0]) * 100

            blob = TextBlob(user_input)
            sentiment_score = blob.sentiment.polarity

            solution_data = generate_solution(prediction)

            # -------- DISPLAY RESULTS -------- #

            st.subheader("🔎 Detected Reason")
            st.success(prediction)

            st.subheader("📊 Confidence")
            st.write(f"{confidence:.2f}%")
            st.progress(int(confidence))

            st.subheader("💬 Sentiment Score")
            st.write(f"{sentiment_score:.2f}")

            st.subheader("💡 Suggestion")
            st.info(solution_data["suggestion"])

            st.subheader("📌 Action Plan")
            for step in solution_data["solutions"]:
                st.write(f"✔ {step}")

            # -------- SAVE HISTORY -------- #

            history = {
                "username": st.session_state.username,
                "date": datetime.now(),
                "text": user_input,
                "prediction": prediction,
                "confidence": confidence,
                "sentiment": sentiment_score
            }

            if os.path.exists("history.csv"):
                df = pd.read_csv("history.csv")
            else:
                df = pd.DataFrame()

            df = pd.concat([df, pd.DataFrame([history])], ignore_index=True)
            df.to_csv("history.csv", index=False)

            st.success("Result saved successfully!")


    # -------- VIEW HISTORY -------- #

    if st.button("View My History"):

        if os.path.exists("history.csv"):
            df = pd.read_csv("history.csv")
            user_data = df[df["username"] == st.session_state.username]

            if user_data.empty:
                st.info("No history found.")
            else:
                st.dataframe(user_data)
        else:
            st.info("No history file found.")


    # -------- LOGOUT -------- #

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()
