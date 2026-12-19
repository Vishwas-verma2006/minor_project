from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ==================== PAGE CONFIGURATION ====================

st.set_page_config(
    page_title="Campus Placement Predictor",
    page_icon="🎓",
    layout="centered"
)


# ==================== MODEL LOADING ====================

@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "placement_predictor.joblib"
    return joblib.load(model_path)


try:
    model = load_model()

except FileNotFoundError:
    st.error(
        "Model file not found. Please keep placement_predictor.joblib "
        "in the same directory as minor_pro.py."
    )
    st.stop()


# ==================== FEATURE NAMES ====================

FEATURE_NAMES = {
    "IQ": "IQ Score",
    "Prev_Sem_Result": "Previous SGPA",
    "CGPA": "CGPA",
    "Academic_Performance": "Academic Performance",
    "Extra_Curricular_Score": "Extracurricular Activities",
    "Communication_Skills": "Communication Skills",
    "Projects_Completed": "Projects Completed",
    "Internship_Experience_Yes": "Internship Experience"
}


# ==================== TITLE AND DESCRIPTION ====================

st.title("🎓 Campus Placement Predictor")

st.subheader("Discover Your Placement Potential")

st.caption(
    "Enter your academic and professional details to receive "
    "a placement prediction and personalized improvement suggestions."
)

st.info(
    "This machine learning model is trained on historical student "
    "placement data. Predictions are estimates and should be used "
    "for educational guidance only.",
    icon="ℹ️"
)

st.divider()


# ==================== USER INPUT FUNCTION ====================

def user_input():

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):

            st.markdown("#### 📚 Academic Profile")

            cgpa = st.number_input(
                "CGPA",
                min_value=0.0,
                max_value=10.0,
                value=0.0,
                step=0.1,
                help="Enter your Cumulative Grade Point Average."
            )

            sgpa = st.number_input(
                "Previous Semester SGPA",
                min_value=0.0,
                max_value=10.0,
                value=0.0,
                step=0.1,
                help="Enter your previous semester grade point average."
            )

            iq = st.number_input(
                "IQ Score",
                min_value=0,
                max_value=160,
                value=0,
                step=1,
                help="Enter your measured IQ score. Guessing may affect the prediction."
            )

            academic = st.slider(
                "Academic Performance",
                min_value=1,
                max_value=10,
                value=0,
                step=1,
                help="Rate your overall academic performance."
            )

    with col2:
        with st.container(border=True):

            st.markdown("#### 💼 Professional Skills")

            projects = st.number_input(
                "Projects Completed",
                min_value=0,
                max_value=50,
                value=0,
                step=1,
                help="Enter the number of completed projects."
            )

            intern_choice = st.selectbox(
                "Internship Experience",
                options=["No", "Yes"],
                index=0,
                help="Have you completed any internship?"
            )

            comm_skill = st.slider(
                "Communication Skills",
                min_value=1.0,
                max_value=10.0,
                value=0.0,
                step=0.5,
                help="Rate your communication skills."
            )

            extra = st.slider(
                "Extracurricular Activities",
                min_value=0,
                max_value=10,
                value=0,
                step=1,
                help="Rate your participation in extracurricular activities."
            )

    # Convert internship experience into numerical format
    intern_flag = 1 if intern_choice == "Yes" else 0

    # Features for the trained machine learning model
    features = {
        "IQ": [iq],
        "Prev_Sem_Result": [sgpa],
        "CGPA": [cgpa],
        "Academic_Performance": [academic],
        "Extra_Curricular_Score": [extra],
        "Communication_Skills": [comm_skill],
        "Projects_Completed": [projects],
        "Internship_Experience_Yes": [intern_flag]
    }

    # Raw inputs for personalized recommendations
    raw_inputs = {
        "cgpa": cgpa,
        "sgpa": sgpa,
        "iq": iq,
        "academic": academic,
        "comm_skill": comm_skill,
        "extra": extra,
        "projects": projects,
        "intern_flag": intern_flag
    }

    input_df = pd.DataFrame(features)

    return input_df, raw_inputs


# ==================== RECOMMENDATION FUNCTION ====================

def generate_feedback(data):

    strengths = []
    tips = []

    # CGPA analysis
    if data["cgpa"] >= 8.0:
        strengths.append(
            "Strong academic performance with a good CGPA."
        )

    elif data["cgpa"] < 7.0:
        tips.append(
            "Improve your CGPA by focusing on core subjects "
            "and maintaining a consistent study schedule."
        )

    # Previous semester analysis
    if data["sgpa"] >= 8.0:
        strengths.append(
            "Good performance in your previous semester."
        )

    elif data["sgpa"] < data["cgpa"] - 0.5:
        tips.append(
            "Focus on improving your semester performance "
            "through regular revision and practice."
        )

    # Academic performance analysis
    if data["academic"] >= 8:
        strengths.append(
            "Strong academic knowledge and understanding."
        )

    elif data["academic"] < 6:
        tips.append(
            "Strengthen your academic fundamentals and "
            "revise important technical subjects."
        )

    # Communication skills analysis
    if data["comm_skill"] >= 8:
        strengths.append(
            "Strong self-reported communication skills."
        )

    elif data["comm_skill"] < 6.5:
        tips.append(
            "Improve communication skills through mock interviews, "
            "group discussions and regular speaking practice."
        )

    # Project experience analysis
    if data["projects"] >= 3:
        strengths.append(
            "Good project experience to discuss during interviews."
        )

    elif data["projects"] < 2:
        tips.append(
            "Build at least two real-world projects and "
            "maintain a well-documented GitHub portfolio."
        )

    # Internship experience analysis
    if data["intern_flag"] == 1:
        strengths.append(
            "Practical industry exposure through internship experience."
        )

    else:
        tips.append(
            "Apply for internships to gain practical industry "
            "experience and professional exposure."
        )

    # Extracurricular activities analysis
    if data["extra"] >= 7:
        strengths.append(
            "Active participation in extracurricular activities."
        )

    elif data["extra"] < 4:
        tips.append(
            "Participate in hackathons, technical events, "
            "college clubs and team-based activities."
        )

    return strengths, tips


# ==================== COLLECT USER INPUT ====================

input_df, raw_inputs = user_input()


# ==================== SESSION STATE ====================

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "probability" not in st.session_state:
    st.session_state.probability = None

# Automatically clear previous results when inputs change
if st.session_state.get("previous_inputs") != raw_inputs:

    st.session_state.prediction = None
    st.session_state.probability = None
    st.session_state.previous_inputs = raw_inputs.copy()


# ==================== ACTION BUTTONS ====================

st.divider()

btn_col1, btn_col2 = st.columns([2, 1])

with btn_col1:

    if st.button(
        "🚀 Analyze Placement",
        type="primary",
        width="stretch"
    ):

        # Maintain the same feature order used during training
        input_df = input_df[model.feature_names_in_]

        st.session_state.prediction = model.predict(input_df)[0]

        st.session_state.probability = dict(
            zip(
                model.classes_,
                model.predict_proba(input_df)[0]
            )
        )

with btn_col2:

    if st.button(
        "🔄 Clear Results",
        width="stretch",
        help="Clear prediction results without changing your inputs."
    ):

        st.session_state.prediction = None
        st.session_state.probability = None


# ==================== PREDICTION RESULTS ====================

if (
    st.session_state.prediction is not None
    and st.session_state.probability is not None
):

    st.divider()

    st.subheader("📊 Placement Analysis")

    prediction = st.session_state.prediction

    if prediction == 1:

        st.success(
            "🎉 Your profile indicates a positive placement outlook. "
            "Keep developing your skills and preparing for interviews."
        )

    else:

        st.warning(
            "📈 Your current profile indicates a lower placement "
            "likelihood. Review the suggestions below to identify "
            "areas you can work on."
        )


    # ==================== PROBABILITY DISPLAY ====================

    placed_pct = float(st.session_state.probability[1]) * 100
    not_placed_pct = float(st.session_state.probability[0]) * 100

    m1, m2 = st.columns(2)

    with m1:
        st.metric(
            label="✅ Placement Probability",
            value=f"{placed_pct:.2f}%",
            border=True
        )

    with m2:
        st.metric(
            label="📉 Non-Placement Probability",
            value=f"{not_placed_pct:.2f}%",
            border=True
        )

    st.write("")

    st.progress(
        min(max(placed_pct / 100.0, 0.0), 1.0),
        text=f"Estimated Placement Probability: {placed_pct:.2f}%"
    )

    st.caption(
        "These probabilities are generated by the trained model. "
        "Even a 0% or 100% estimate does not guarantee an outcome."
    )


    # ==================== PERSONALIZED FEEDBACK ====================

    st.divider()
    with st.expander("🔍 View Personalized Feedback"):
            
        st.subheader("🎯 Personalized Feedback")

        st.caption(
            "These suggestions are generated using predefined rules "
            "based on your entered profile."
        )

        strengths, tips = generate_feedback(raw_inputs)

        feedback_col1, feedback_col2 = st.columns(2)

        with feedback_col1:

            st.markdown("#### 💪 Your Strengths")

            if strengths:

                for strength in strengths:
                    st.success(strength, icon="✅")

            else:

                st.info(
                    "Keep developing your academic, technical "
                    "and professional skills.",
                    icon="🌱"
                )

        with feedback_col2:

            st.markdown("#### 💡 Areas for Improvement")

            if tips:

                for tip in tips:
                    st.warning(tip, icon="💡")

            else:

                st.success(
                    "Your profile meets the current recommendation "
                    "targets. Keep practising and preparing for interviews.",
                    icon="🌟"
                )


# ==================== FEATURE IMPORTANCE ====================

st.divider()

if hasattr(model, "feature_importances_"):

    with st.expander("📈 Understand the Model — Feature Importance"):

        st.write(
            "The following chart shows the overall importance "
            "of different features in the trained Random Forest model."
        )

        importance_df = pd.DataFrame(
            {
                "Feature": [
                    FEATURE_NAMES.get(column, column)
                    for column in model.feature_names_in_
                ],

                "Importance (%)": model.feature_importances_ * 100
            }
        )

        importance_df = importance_df.sort_values(
            by="Importance (%)",
            ascending=False
        )

        st.bar_chart(
            importance_df,
            x="Feature",
            y="Importance (%)",
            color="#4F46E5",
            horizontal=True,
            sort=False
        )

        st.caption(
            "Feature importance represents the overall behavior "
            "of the trained model. It does not directly explain "
            "an individual student's prediction."
        )

        st.dataframe(
            importance_df.style.format(
                {"Importance (%)": "{:.2f}%"}
            ),
            hide_index=True,
            width="stretch"
        )


# ==================== ABOUT THE PROJECT ====================

with st.expander("ℹ️ About This Project"):

    st.markdown(
        """
        **Campus Placement Predictor** is a machine learning-based
        application designed to estimate student placement likelihood
        using academic and professional information.

        #### Technologies Used

        - Python
        - Streamlit
        - Pandas
        - Scikit-learn
        - Joblib

        #### Machine Learning Model

        - **Algorithm:** Random Forest Classifier
        - **Problem Type:** Binary Classification
        - **Input Features:** 8
        - **Output Classes:** Placed and Not Placed

        #### Application Features

        - Placement prediction
        - Probability estimation
        - Personalized recommendations
        - Strength identification
        - Feature importance visualization

        #### Disclaimer

        This application is intended for educational purposes.
        Actual placement outcomes depend on many additional factors,
        including interview performance, job requirements,
        recruitment opportunities and market conditions.
        """
    )


# ==================== FOOTER ====================

st.divider()

st.caption(
    "🎓 Campus Placement Predictor | "
    "Powered by Machine Learning & Streamlit"
)