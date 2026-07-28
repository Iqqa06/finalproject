import json
from pathlib import Path

import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Ethical AI Recidivism Dashboard",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

TABLES_DIR = BASE_DIR / "output" / "tables"
FIGURES_DIR = TABLES_DIR / "figures"
MODEL_DIR = TABLES_DIR / "model"

METADATA_FILE = TABLES_DIR / "project_metadata.json"


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-size: 15.5px;
    }

    .block-container {
        max-width: 1420px;
        padding-top: 1rem;
        padding-bottom: 2rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
    }

    h1 {
        font-size: 2.3rem !important;
        margin-bottom: 0.6rem !important;
    }

    h2 {
        font-size: 1.7rem !important;
        margin-top: 1rem !important;
        margin-bottom: 0.6rem !important;
    }

    h3 {
        font-size: 1.25rem !important;
        margin-top: 0.7rem !important;
        margin-bottom: 0.45rem !important;
    }

    p,
    li,
    label {
        font-size: 0.98rem !important;
        line-height: 1.5;
    }

    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        line-height: 1.15;
        margin-bottom: 0.2rem;
    }

    .main-subtitle {
        font-size: 1.05rem;
        opacity: 0.76;
        margin-bottom: 1rem;
    }

    .section-card {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 12px;
        padding: 1rem;
        min-height: 145px;
        background: rgba(128, 128, 128, 0.05);
    }

    .section-card h3 {
        margin-top: 0 !important;
        margin-bottom: 0.4rem !important;
    }

    .workflow-card {
        text-align: center;
        border: 1px solid rgba(128, 128, 128, 0.32);
        border-radius: 10px;
        padding: 10px 4px;
        min-height: 78px;
        background: rgba(128, 128, 128, 0.04);
    }

    .workflow-number {
        font-size: 1.15rem;
        font-weight: 800;
    }

    .workflow-name {
        font-size: 0.8rem;
        margin-top: 6px;
        line-height: 1.2;
    }

    .warning-card {
        border-left: 5px solid #f0ad4e;
        padding: 0.9rem;
        border-radius: 8px;
        background: rgba(240, 173, 78, 0.08);
        font-size: 0.92rem;
    }

    .success-card {
        border-left: 5px solid #2ecc71;
        padding: 0.9rem;
        border-radius: 8px;
        background: rgba(46, 204, 113, 0.08);
        font-size: 0.92rem;
    }

    [data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 12px;
        padding: 12px 14px;
        background: rgba(128, 128, 128, 0.05);
        min-height: 105px;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.88rem !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.65rem !important;
        font-weight: 700;
    }

    [data-testid="stDataFrame"] {
        font-size: 0.88rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.2);
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        font-size: 0.92rem !important;
    }

    div[data-testid="stImage"] img {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

@st.cache_data
def load_metadata():
    """Load project metadata from JSON."""

    if not METADATA_FILE.exists():
        return {}

    try:
        with open(
            METADATA_FILE,
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        st.error(f"Could not read project metadata: {error}")
        return {}


@st.cache_data
def load_csv(filename):
    """Load a CSV file from the tables directory."""

    file_path = TABLES_DIR / filename

    if not file_path.exists():
        return None

    try:
        return pd.read_csv(file_path)

    except Exception as error:
        st.error(f"Could not read {filename}: {error}")
        return None


def show_figure(
    filename,
    caption=None,
    width=None,
):
    """Display a saved PNG figure."""

    figure_path = FIGURES_DIR / filename

    if not figure_path.exists():
        st.warning(f"Figure not found: {filename}")
        return

    if width is None:
        st.image(
            str(figure_path),
            caption=caption,
            use_container_width=True,
        )
    else:
        st.image(
            str(figure_path),
            caption=caption,
            width=width,
        )


def show_centered_figure(
    filename,
    caption=None,
    width=550,
):
    """Display a medium-sized figure in the centre."""

    figure_path = FIGURES_DIR / filename

    if not figure_path.exists():
        st.warning(f"Figure not found: {filename}")
        return

    left_space, image_column, right_space = st.columns(
        [1, 2, 1]
    )

    with image_column:
        st.image(
            str(figure_path),
            caption=caption,
            width=width,
        )


def format_value(value, decimals=3):
    """Format numeric values for KPI cards."""

    try:
        return f"{float(value):.{decimals}f}"

    except (TypeError, ValueError):
        return "N/A"


def find_column(dataframe, possible_names):
    """Find a column using several possible names."""

    if dataframe is None:
        return None

    normalized_columns = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for name in possible_names:
        normalized_name = str(name).strip().lower()

        if normalized_name in normalized_columns:
            return normalized_columns[normalized_name]

    return None


def get_best_model_row(
    model_results_dataframe,
    selected_model_name,
):
    """Return the row containing the selected best model."""

    if (
        model_results_dataframe is None
        or model_results_dataframe.empty
    ):
        return None

    model_column = find_column(
        model_results_dataframe,
        [
            "Model",
            "model",
            "Model Name",
            "model_name",
        ],
    )

    if model_column is None:
        return model_results_dataframe.iloc[0]

    matching_rows = model_results_dataframe[
        model_results_dataframe[model_column]
        .astype(str)
        .str.strip()
        .str.lower()
        == str(selected_model_name).strip().lower()
    ]

    if matching_rows.empty:
        return model_results_dataframe.iloc[0]

    return matching_rows.iloc[0]


def get_row_metric(row, possible_names):
    """Get a metric from a model-results row."""

    if row is None:
        return "N/A"

    normalized_index = {
        str(column).strip().lower(): column
        for column in row.index
    }

    for name in possible_names:
        normalized_name = str(name).strip().lower()

        if normalized_name in normalized_index:
            original_column = normalized_index[normalized_name]

            return format_value(
                row[original_column]
            )

    return "N/A"


def show_dataframe(
    dataframe,
    missing_message,
):
    """Display a dataframe or a useful warning."""

    if dataframe is None:
        st.warning(missing_message)
        return

    if dataframe.empty:
        st.info(
            "The file was loaded successfully, "
            "but it contains no rows."
        )
        return

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True,
    )


def show_numeric_chart(
    dataframe,
    key_prefix,
):
    """Create a simple interactive metric chart."""

    if dataframe is None or dataframe.empty:
        return

    numeric_columns = dataframe.select_dtypes(
        include="number"
    ).columns.tolist()

    text_columns = dataframe.select_dtypes(
        exclude="number"
    ).columns.tolist()

    if not numeric_columns:
        return

    selected_metric = st.selectbox(
        "Select a metric to visualise",
        numeric_columns,
        key=f"{key_prefix}_metric",
    )

    if text_columns:
        label_column = text_columns[0]

        chart_data = dataframe[
            [label_column, selected_metric]
        ].copy()

        chart_data = chart_data.dropna()
        chart_data = chart_data.set_index(label_column)

    else:
        chart_data = dataframe[
            [selected_metric]
        ].dropna()

    if not chart_data.empty:
        st.bar_chart(
            chart_data,
            height=330,
        )


# =========================================================
# LOAD MAIN PROJECT DATA
# =========================================================

metadata = load_metadata()

model_results = load_csv(
    "baseline_model_results.csv"
)

best_model = metadata.get(
    "selected_baseline_model",
    metadata.get(
        "best_model",
        "Not available",
    ),
)

best_model_row = get_best_model_row(
    model_results,
    best_model,
)

best_f1 = get_row_metric(
    best_model_row,
    [
        "F1 Score",
        "F1",
        "f1_score",
        "f1",
    ],
)

best_balanced_accuracy = get_row_metric(
    best_model_row,
    [
        "Balanced Accuracy",
        "Balanced_Accuracy",
        "balanced_accuracy",
    ],
)

best_roc_auc = get_row_metric(
    best_model_row,
    [
        "ROC AUC",
        "ROC_AUC",
        "roc_auc",
        "AUC",
    ],
)

best_accuracy = get_row_metric(
    best_model_row,
    [
        "Accuracy",
        "accuracy",
    ],
)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("⚖️ Ethical AI")

st.sidebar.caption(
    "Criminal Justice Recidivism Prediction"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Model Performance",
        "⚖️ Fairness Analysis",
        "🔄 Bias Mitigation",
        "🧠 Explainable AI",
        "📁 Dataset",
        "ℹ️ About",
    ],
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    Explore model performance, fairness,
    mitigation outcomes and explainability.
    """
)

st.sidebar.warning(
    """
    Academic research only.

    Predictions must not be used as the sole
    basis for criminal-justice decisions.
    """
)


# =========================================================
# HOME PAGE
# =========================================================

if page == "🏠 Home":

    st.markdown(
        """
        <div class="main-title">
            Ethical AI for Criminal Justice
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="main-subtitle">
            Recidivism prediction, fairness evaluation,
            bias mitigation and explainable artificial intelligence
        </div>
        """,
        unsafe_allow_html=True,
    )

    home_col1, home_col2, home_col3, home_col4 = st.columns(4)

    with home_col1:
        st.metric(
            "🏆 Selected Model",
            best_model,
        )

    with home_col2:
        st.metric(
            "🎯 F1 Score",
            best_f1,
        )

    with home_col3:
        st.metric(
            "⚖️ Balanced Accuracy",
            best_balanced_accuracy,
        )

    with home_col4:
        st.metric(
            "📈 ROC AUC",
            best_roc_auc,
        )

    st.markdown("---")

    st.subheader("Executive Summary")

    st.markdown(
        f"""
        Multiple machine-learning models were evaluated for predicting
        two-year recidivism. **{best_model}** was selected as the best
        baseline model using F1 Score as the primary ranking measure,
        followed by Balanced Accuracy and ROC AUC.

        The project also evaluates demographic fairness, compares
        outcomes before and after bias mitigation, and uses SHAP
        analysis to explain the model's predictions.
        """
    )

    objective_column, coverage_column = st.columns(2)

    with objective_column:
        st.markdown(
            """
            <div class="section-card">
                <h3>Research Objectives</h3>
                <p>
                    Develop recidivism prediction models, compare
                    predictive performance, audit fairness across
                    demographic groups, apply bias mitigation and
                    improve model transparency.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with coverage_column:
        st.markdown(
            """
            <div class="section-card">
                <h3>Dashboard Coverage</h3>
                <p>
                    Model results, confusion matrices, fairness by
                    race and sex, mitigation comparisons, SHAP
                    explainability and dataset information.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    st.subheader("Project Workflow")

    workflow_steps = [
        ("1", "Data Preparation"),
        ("2", "Missing Values"),
        ("3", "Model Training"),
        ("4", "Performance"),
        ("5", "Fairness Audit"),
        ("6", "Bias Mitigation"),
        ("7", "Explainability"),
    ]

    workflow_columns = st.columns(7)

    for column, (number, name) in zip(
        workflow_columns,
        workflow_steps,
    ):
        with column:
            st.markdown(
                f"""
                <div class="workflow-card">
                    <div class="workflow-number">
                        {number}
                    </div>
                    <div class="workflow-name">
                        {name}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    st.markdown(
        """
        <div class="warning-card">
            <strong>Ethical-use warning:</strong>
            This dashboard is intended for academic research and
            demonstration. Predictions must not be used as the sole
            basis for detention, sentencing, parole, supervision or
            other criminal-justice decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# MODEL PERFORMANCE PAGE
# =========================================================

elif page == "📊 Model Performance":

    st.title("📊 Model Performance")

    st.write(
        """
        Compare the predictive performance of the baseline
        machine-learning models.
        """
    )

    performance_col1, performance_col2, performance_col3, performance_col4 = (
        st.columns(4)
    )

    with performance_col1:
        st.metric(
            "Best Model",
            best_model,
        )

    with performance_col2:
        st.metric(
            "F1 Score",
            best_f1,
        )

    with performance_col3:
        st.metric(
            "Accuracy",
            best_accuracy,
        )

    with performance_col4:
        st.metric(
            "ROC AUC",
            best_roc_auc,
        )

    st.markdown("---")

    st.subheader("Baseline Model Results")

    show_dataframe(
        model_results,
        "baseline_model_results.csv was not found.",
    )

    if model_results is not None:
        show_numeric_chart(
            model_results,
            "model_results",
        )

    st.markdown("---")

    st.subheader("Model Comparison Figures")

    figure_col1, figure_col2 = st.columns(2)

    with figure_col1:
        show_figure(
            "model_f1_comparison.png",
            "F1-score comparison across models",
        )

    with figure_col2:
        show_figure(
            "model_performance_heatmap.png",
            "Model performance heatmap",
        )

    st.markdown("---")

    st.subheader("Confusion Matrix")

    selected_model = st.selectbox(
        "Choose a model",
        [
            "Random Forest",
            "Logistic Regression",
            "Linear SVM",
            "Gradient Boosting",
        ],
    )

    confusion_matrix_files = {
        "Random Forest":
            "Random_Forest_confusion_matrix.png",

        "Logistic Regression":
            "Logistic_Regression_confusion_matrix.png",

        "Linear SVM":
            "Linear_SVM_confusion_matrix.png",

        "Gradient Boosting":
            "Gradient_Boosting_confusion_matrix.png",
    }

    show_centered_figure(
        confusion_matrix_files[selected_model],
        f"{selected_model} confusion matrix",
        width=550,
    )

    with st.expander(
        "How to interpret the confusion matrix"
    ):
        st.markdown(
            """
            - **True negative:** No recidivism correctly predicted.
            - **False positive:** Recidivism predicted but did not occur.
            - **False negative:** No recidivism predicted but it occurred.
            - **True positive:** Recidivism correctly predicted.

            False-positive and false-negative errors can have different
            ethical consequences in criminal-justice settings.
            """
        )
        # =========================================================
# FAIRNESS ANALYSIS PAGE
# =========================================================

elif page == "⚖️ Fairness Analysis":

    st.title("⚖️ Fairness Analysis")

    st.write(
        """
        Examine whether model outcomes and error rates differ
        across demographic groups.
        """
    )

    fairness_overall = load_csv(
        "baseline_fairness_overall.csv"
    )

    fairness_race = load_csv(
        "baseline_fairness_by_race.csv"
    )

    fairness_sex = load_csv(
        "baseline_fairness_by_sex.csv"
    )

    fairness_col1, fairness_col2, fairness_col3 = st.columns(3)

    with fairness_col1:
        st.metric(
            "Overall Results",
            (
                len(fairness_overall)
                if fairness_overall is not None
                else "N/A"
            ),
        )

    with fairness_col2:
        st.metric(
            "Race Results",
            (
                len(fairness_race)
                if fairness_race is not None
                else "N/A"
            ),
        )

    with fairness_col3:
        st.metric(
            "Sex Results",
            (
                len(fairness_sex)
                if fairness_sex is not None
                else "N/A"
            ),
        )

    st.markdown("---")

    fairness_option = st.selectbox(
        "Select fairness analysis",
        [
            "Overall Fairness",
            "Fairness by Race",
            "Fairness by Sex",
        ],
    )

    if fairness_option == "Overall Fairness":
        fairness_data = fairness_overall

    elif fairness_option == "Fairness by Race":
        fairness_data = fairness_race

    else:
        fairness_data = fairness_sex

    st.subheader(fairness_option)

    show_dataframe(
        fairness_data,
        "The selected fairness CSV file was not found.",
    )

    if fairness_data is not None:
        show_numeric_chart(
            fairness_data,
            "fairness_results",
        )

    st.markdown("---")

    st.subheader("Fairness Before and After Mitigation")

    protected_attribute = st.radio(
        "Choose protected attribute",
        [
            "Race",
            "Sex",
        ],
        horizontal=True,
    )

    before_column, after_column = st.columns(2)

    if protected_attribute == "Race":

        with before_column:
            show_figure(
                "before_mitigation_race_heatmap.png",
                "Race fairness before mitigation",
            )

        with after_column:
            show_figure(
                "after_mitigation_race_heatmap.png",
                "Race fairness after mitigation",
            )

    else:

        with before_column:
            show_figure(
                "before_mitigation_sex_heatmap.png",
                "Sex fairness before mitigation",
            )

        with after_column:
            show_figure(
                "after_mitigation_sex_heatmap.png",
                "Sex fairness after mitigation",
            )

    with st.expander("Understanding fairness metrics"):
        st.markdown(
            """
            Fairness metrics compare model behaviour between groups.

            Measures may include selection rate, false-positive rate,
            false-negative rate, recall, demographic parity difference
            and equalized odds difference.

            Results should be interpreted alongside sample size,
            uncertainty, data quality and legal context.
            """
        )


# =========================================================
# BIAS MITIGATION PAGE
# =========================================================

elif page == "🔄 Bias Mitigation":

    st.title("🔄 Bias Mitigation")

    st.write(
        """
        Compare predictive performance and fairness before and
        after applying bias-mitigation techniques.
        """
    )

    before_after_performance = load_csv(
        "before_after_performance.csv"
    )

    before_after_fairness = load_csv(
        "before_after_fairness_overall.csv"
    )

    race_fairness = load_csv(
        "before_after_relevant_race_fairness.csv"
    )

    race_group_metrics = load_csv(
        "before_after_relevant_race_group_metrics.csv"
    )

    mitigation_col1, mitigation_col2, mitigation_col3 = st.columns(3)

    with mitigation_col1:
        st.metric(
            "Performance Records",
            (
                len(before_after_performance)
                if before_after_performance is not None
                else "N/A"
            ),
        )

    with mitigation_col2:
        st.metric(
            "Fairness Records",
            (
                len(before_after_fairness)
                if before_after_fairness is not None
                else "N/A"
            ),
        )

    with mitigation_col3:
        st.metric(
            "Race Comparisons",
            (
                len(race_fairness)
                if race_fairness is not None
                else "N/A"
            ),
        )

    st.markdown("---")

    performance_tab, fairness_tab, race_tab = st.tabs(
        [
            "📊 Performance",
            "⚖️ Overall Fairness",
            "👥 Race Group Results",
        ]
    )

    with performance_tab:

        st.subheader(
            "Performance Before and After Mitigation"
        )

        show_dataframe(
            before_after_performance,
            "before_after_performance.csv was not found.",
        )

        if before_after_performance is not None:
            show_numeric_chart(
                before_after_performance,
                "mitigation_performance",
            )

    with fairness_tab:

        st.subheader(
            "Overall Fairness Before and After Mitigation"
        )

        show_dataframe(
            before_after_fairness,
            "before_after_fairness_overall.csv was not found.",
        )

        if before_after_fairness is not None:
            show_numeric_chart(
                before_after_fairness,
                "mitigation_fairness",
            )

    with race_tab:

        st.subheader(
            "Relevant Race Fairness Comparison"
        )

        show_dataframe(
            race_fairness,
            "before_after_relevant_race_fairness.csv was not found.",
        )

        st.subheader(
            "Relevant Race Group Metrics"
        )

        show_dataframe(
            race_group_metrics,
            "before_after_relevant_race_group_metrics.csv was not found.",
        )

    st.markdown("---")

    st.markdown(
        """
        <div class="success-card">
            <strong>Interpretation:</strong>
            Bias mitigation should be assessed as a trade-off between
            improved fairness and retained predictive performance.
        </div>
        """,
        unsafe_allow_html=True,
    )
    # =========================================================
# EXPLAINABLE AI PAGE
# =========================================================

elif page == "🧠 Explainable AI":

    st.title("🧠 Explainable AI")

    st.write(
        f"""
        SHAP analysis explains which features influence predictions
        made by the selected model: **{best_model}**.
        """
    )

    shap_data = load_csv(
        "shap_feature_importance.csv"
    )

    explain_col1, explain_col2, explain_col3 = st.columns(3)

    with explain_col1:
        st.metric(
            "Explained Model",
            best_model,
        )

    with explain_col2:
        st.metric(
            "Features Ranked",
            len(shap_data) if shap_data is not None else "N/A",
        )

    with explain_col3:
        st.metric(
            "Method",
            "SHAP",
        )

    st.markdown("---")

    st.subheader("SHAP Feature Importance")

    show_dataframe(
        shap_data,
        "shap_feature_importance.csv was not found.",
    )

    if shap_data is not None:
        show_numeric_chart(
            shap_data,
            "shap_importance",
        )

    st.markdown("---")

    tab1, tab2 = st.tabs(
        [
            "Feature Importance",
            "SHAP Summary",
        ]
    )

    with tab1:
        show_figure(
            "shap_feature_importance.png",
            "Global SHAP feature importance",
        )

    with tab2:
        show_figure(
            "shap_summary.png",
            "SHAP summary plot",
        )

    st.warning(
        """
        SHAP explains how features influence predictions.
        It does not demonstrate causal relationships.
        """
    )

    with st.expander("What is SHAP?"):
        st.markdown(
            """
            SHAP (SHapley Additive exPlanations) assigns an
            importance value to every feature for each prediction.

            Larger absolute SHAP values indicate greater influence
            on the model output.
            """
        )


# =========================================================
# DATASET PAGE
# =========================================================

elif page == "📁 Dataset":

    st.title("📁 Dataset")

    primary_dataset = metadata.get(
        "primary_dataset",
        "COMPAS",
    )

    target_name = metadata.get(
        "target",
        metadata.get(
            "target_variable",
            "two_year_recid",
        ),
    )

    target_data = load_csv(
        "target_distribution.csv"
    )

    dataset_col1, dataset_col2, dataset_col3, dataset_col4 = st.columns(4)

    with dataset_col1:
        st.metric(
            "Dataset",
            primary_dataset,
        )

    with dataset_col2:
        st.metric(
            "Target",
            target_name,
        )

    with dataset_col3:
        st.metric(
            "Missing Values",
            "Handled",
        )

    with dataset_col4:
        st.metric(
            "Imputation",
            "Median / Mode",
        )

    st.markdown("---")

    st.subheader("Target Distribution")

    show_dataframe(
        target_data,
        "target_distribution.csv was not found.",
    )

    show_centered_figure(
        "target_distribution.png",
        "Target Distribution",
        width=650,
    )

    st.info(
        """
        Target value 0 represents no recorded two-year recidivism.

        Target value 1 represents recorded two-year recidivism.
        """
    )

    st.markdown("---")

    st.subheader("Missing Value Handling")

    st.markdown(
        """
        Missing values were handled during preprocessing.

        - Numeric variables → Median Imputation

        - Categorical variables → Most Frequent Imputation

        The preprocessing pipeline was consistently applied during
        training and evaluation.
        """
    )

    with st.expander("Project Metadata"):
        if metadata:
            st.json(metadata)
        else:
            st.warning(
                "project_metadata.json could not be loaded."
            )


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "ℹ️ About":

    st.title("ℹ️ About the Project")

    project_title = metadata.get(
        "project_title",
        "Ethical AI Recidivism Prediction",
    )

    about_col1, about_col2, about_col3 = st.columns(3)

    with about_col1:
        st.metric(
            "Research Area",
            "Ethical AI",
        )

    with about_col2:
        st.metric(
            "Application",
            "Criminal Justice",
        )

    with about_col3:
        st.metric(
            "Selected Model",
            best_model,
        )

    st.markdown("---")

    st.subheader(project_title)

    st.markdown(
        """
        This MSc dissertation investigates predictive performance,
        fairness, bias mitigation and explainability in criminal
        justice recidivism prediction.

        The dashboard provides an interactive interface for
        exploring model performance, fairness metrics, mitigation
        outcomes and SHAP explanations.
        """
    )

    st.markdown("---")

    st.subheader("Project Components")

    st.markdown(
        """
        - Data preparation

        - Missing value handling

        - Machine learning model development

        - Baseline model comparison

        - Fairness analysis

        - Bias mitigation

        - Explainable AI using SHAP

        - Interactive Streamlit dashboard
        """
    )

    st.markdown("---")

    st.subheader("Technologies Used")

    st.write(
        """
        Python, Pandas, NumPy, Scikit-learn,
        Fairlearn, SHAP, Matplotlib and Streamlit.
        """
    )

    st.markdown("---")

    st.subheader("Ethical Considerations")

    st.write(
        """
        Predictive models in criminal justice should support,
        not replace, human decision-making.

        Fairness, transparency, accountability and explainability
        are essential when deploying AI systems in high-impact
        domains.
        """
    )

    st.warning(
        """
        This dashboard is intended for academic research only and
        should not be used as an operational criminal justice
        decision-support system.
        """
    )