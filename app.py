
import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.tree import plot_tree, export_text

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Automobile Performance Prediction",
    page_icon="🚗",
    layout="wide"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #17365D;
}

.subtitle {
    font-size: 15px;
    color: #64748B;
    margin-bottom: 25px;
}

.info-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #DCE5EF;
    margin-bottom: 15px;
}

.metric-label {
    color: #64748B;
    font-size: 13px;
}

.metric-value {
    color: #17365D;
    font-size: 24px;
    font-weight: bold;
}

.result-card {
    background-color: #E8F1FF;
    border: 1px solid #C5D9F5;
    padding: 25px;
    border-radius: 14px;
    text-align: center;
    margin-top: 20px;
}

.result-label {
    color: #315B91;
    font-size: 16px;
    font-weight: 600;
}

.result-value {
    color: #123D70;
    font-size: 38px;
    font-weight: 800;
}

div.stFormSubmitButton > button {
    background-color: #174A7E;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    width: 100%;
    padding: 12px;
}

div.stFormSubmitButton > button:hover {
    background-color: #0F355C;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #17365D;
}

[data-testid="stSidebar"] * {
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    model_path = (
        Path(__file__).parent /
        "finalized_model_Decision_Tree.pkl"
    )

    with open(model_path, "rb") as file:
        return pickle.load(file)


try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# =====================================================
# FEATURE INFORMATION
# =====================================================

features = [
    "Engine_CC",
    "Horsepower",
    "Vehicle_Weight",
    "Cylinders",
    "Aerodynamic_Drag",
    "Transmission_Gears"
]


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🚗 AUTO ANALYTICS")

    st.markdown("---")

    st.markdown("### Model Information")

    st.write("**Algorithm:** Decision Tree Regressor")

    st.write("**Learning Type:** Supervised Learning")

    st.write("**Problem Type:** Regression")

    st.write("**Dataset:** Automobile Performance")

    st.markdown("---")

    st.markdown("### Input Features")

    for i, feature in enumerate(features, 1):
        st.write(f"{i}. {feature}")

    st.markdown("---")

    st.caption("Machine Learning Prediction System")


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown(
    '<div class="main-title">'
    'Automobile Performance Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Vehicle Performance Estimation '
    'Using Decision Tree Regression'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# DASHBOARD METRICS
# =====================================================

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="info-card">
        <div class="metric-label">MACHINE LEARNING MODEL</div>
        <div class="metric-value">Decision Tree</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="info-card">
        <div class="metric-label">INPUT FEATURES</div>
        <div class="metric-value">06 Features</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="info-card">
        <div class="metric-label">DATASET RECORDS</div>
        <div class="metric-value">1,000 Records</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# VEHICLE INPUT FORM
# =====================================================

st.markdown("## Vehicle Specifications")

st.write(
    "Enter the vehicle specifications to generate a prediction."
)

with st.form("prediction_form"):

    left, right = st.columns(2)

    with left:

        engine_cc = st.number_input(
            "Engine Capacity (CC)",
            min_value=0.0,
            value=3061.0,
            step=100.0
        )

        horsepower = st.number_input(
            "Horsepower",
            min_value=0.0,
            value=181.7,
            step=1.0
        )

        vehicle_weight = st.number_input(
            "Vehicle Weight (KG)",
            min_value=0.0,
            value=2487.0,
            step=50.0
        )

    with right:

        cylinders = st.number_input(
            "Number of Cylinders",
            min_value=1,
            value=6,
            step=1
        )

        aerodynamic_drag = st.number_input(
            "Aerodynamic Drag",
            min_value=0.0,
            value=0.341,
            step=0.01,
            format="%.3f"
        )

        transmission_gears = st.number_input(
            "Transmission Gears",
            min_value=1,
            value=5,
            step=1
        )

    st.markdown("---")

    predict_button = st.form_submit_button(
        "Generate Prediction",
        use_container_width=True
    )


# =====================================================
# PREDICTION RESULT
# =====================================================

if predict_button:

    try:

        input_data = pd.DataFrame(
            [[
                engine_cc,
                horsepower,
                vehicle_weight,
                cylinders,
                aerodynamic_drag,
                transmission_gears
            ]],
            columns=features
        )

        # Generate prediction
        raw_prediction = model.predict(input_data)

        prediction_values = np.asarray(
            raw_prediction
        ).reshape(-1)

        if prediction_values.size == 0:
            raise ValueError("Model returned an empty prediction.")

        if not np.all(np.isfinite(prediction_values)):
            raise ValueError("Model returned invalid numerical values.")

        st.markdown("---")

        st.markdown("## Prediction Results")

        if prediction_values.size == 1:

            prediction = float(prediction_values[0])

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">
                        PREDICTED VALUE
                    </div>
                    <div class="result-value">
                        {prediction:,.2f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.info("Multiple output values were generated.")

            st.dataframe(
                pd.DataFrame({
                    "Output": [
                        f"Prediction {i+1}"
                        for i in range(len(prediction_values))
                    ],
                    "Predicted Value": prediction_values
                }),
                use_container_width=True,
                hide_index=True
            )

        st.success("Prediction generated successfully!")

        st.markdown("### Vehicle Input Summary")

        summary = pd.DataFrame({
            "Feature": features,
            "Entered Value": input_data.iloc[0].values
        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# =====================================================
# DECISION TREE VISUALIZATION
# =====================================================

st.markdown("---")

st.markdown("## 🌳 Decision Tree Visualization")

st.write(
    "Explore the decision-making structure of the "
    "trained Decision Tree Regression model."
)

if hasattr(model, "tree_"):

    st.info(
        "The following diagram displays the first "
        "three levels of your trained Decision Tree."
    )

    try:

        fig, ax = plt.subplots(figsize=(24, 12))

        plot_tree(
            model,
            feature_names=features,
            filled=True,
            rounded=True,
            max_depth=3,
            fontsize=9,
            impurity=True,
            proportion=False,
            ax=ax
        )

        ax.set_title(
            "Automobile Performance - Decision Tree Regressor",
            fontsize=18,
            fontweight="bold",
            pad=20
        )

        plt.tight_layout()

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

    except Exception as e:

        st.warning(f"Graphical visualization failed: {e}")

        st.markdown("### Text-Based Decision Rules")

        try:
            rules = export_text(
                model,
                feature_names=features,
                max_depth=3
            )

            st.code(rules, language="text")

        except Exception as rule_error:
            st.error(f"Unable to display decision rules: {rule_error}")

else:

    st.error(
        "The loaded model does not expose a Decision Tree structure. "
        "Check whether the saved model is a DecisionTreeRegressor."
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;
    color:#64748B; font-size:13px; padding:15px;">

    Automobile Performance Prediction System

    <br>

    Developed using Python | Scikit-learn | Streamlit

    </div>
    """,
    unsafe_allow_html=True
)
