import streamlit as st

from src.pipeline.predict_pipeline import CustomData, PredictPipeline


st.set_page_config(page_title="Student Exam Performance")
st.title("Student Exam Performance Indicator")
st.subheader("Predict a student's maths score")

with st.form("prediction_form"):
    gender = st.selectbox("Gender", ["female", "male"])
    race_ethnicity = st.selectbox(
        "Race or ethnicity",
        ["group A", "group B", "group C", "group D", "group E"],
    )
    parental_level_of_education = st.selectbox(
        "Parental level of education",
        [
            "associate's degree",
            "bachelor's degree",
            "high school",
            "master's degree",
            "some college",
            "some high school",
        ],
    )
    lunch = st.selectbox("Lunch type", ["free/reduced", "standard"])
    test_preparation_course = st.selectbox(
        "Test preparation course", ["none", "completed"]
    )

    reading_score = st.number_input(
        "Reading score", min_value=0, max_value=100, value=50, step=1
    )
    writing_score = st.number_input(
        "Writing score", min_value=0, max_value=100, value=50, step=1
    )
    submitted = st.form_submit_button("Predict maths score", type="primary")

if submitted:
    data = CustomData(
        gender=gender,
        race_ethnicity=race_ethnicity,
        parental_level_of_education=parental_level_of_education,
        lunch=lunch,
        test_preparation_course=test_preparation_course,
        reading_score=reading_score,
        writing_score=writing_score,
    )
    features = data.get_data_as_dataframe()

    with st.spinner("Generating prediction..."):
        prediction = PredictPipeline().predict(features)

    st.success(f"Predicted maths score: {float(prediction[0]):.2f}")
