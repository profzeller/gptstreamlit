# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)
from sklearn.pipeline import Pipeline

# -----------------------
# Config & Theme
# -----------------------
st.set_page_config(page_title="Fort Hays State — Placement Dashboard",
                   layout="wide",
                   initial_sidebar_state="expanded",
                   page_icon="🎓")

# Branding colors (FHSU-like gold & black)
GOLD = "#FFB81C"
BLACK = "#000000"
BG = "#f8f6f2"

# Custom CSS for header + sidebar gold styling
st.markdown(
    f"""
    <style>
        .reportview-container .main .block-container{{padding-top:1rem;}}
        .app-header {{
            background: linear-gradient(90deg, {BLACK}, {GOLD});
            padding: 18px;
            border-radius: 8px;
            color: white;
        }}
        .big-title {{
            font-size:28px;
            font-weight:700;
            color: {BLACK};
            margin-bottom:0;
        }}
        .sub-title {{
            color: #222;
            margin-top: 4px;
            margin-bottom: 10px;
        }}
        .metric-label {{
            color: #444;
            font-size:12px;
        }}
        .gold-btn {{
            background-color: {GOLD};
            color: {BLACK};
            font-weight:600;
        }}
        .stSidebar .sidebar-content {{
            background-color: {BG};
        }}

        /* Sidebar gold theme */
        div[data-baseweb="slider"] > div > div {{
            background: {GOLD} !important;
        }}
        div[data-baseweb="slider"] > div > div > div {{
            background: {GOLD} !important;
        }}
        .stMultiSelect [data-baseweb="tag"] {{
            background-color: {GOLD} !important;
            color: {BLACK} !important;
        }}
        .stSelectbox [data-baseweb="select"] > div {{
            border-color: {GOLD} !important;
        }}
        div[role="checkbox"] svg {{
            color: {GOLD} !important;
        }}
        div[role="radiogroup"] label div:first-child {{
            border-color: {GOLD} !important;
        }}
        div[role="radiogroup"] label div[aria-checked="true"] {{
            background-color: {GOLD} !important;
        }}

        /* Tabs highlight */
        .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {{
            border-bottom: 3px solid {GOLD} !important;
            color: {GOLD} !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------
# Load Data (cached)
# -----------------------
@st.cache_data(show_spinner=True)
def load_data(path="data/CollegePlacement.csv"):
    df = pd.read_csv(path)
    # Clean up categorical strings
    for col in ["Internship_Experience", "Placement", "College_ID"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df

df = load_data()

# Add header
st.markdown(f"""
<div class="app-header">
  <div style="display:flex; align-items:center; gap:16px;">
    <div style="width:64px; height:64px; border-radius:6px; background:{GOLD}; display:flex; align-items:center; justify-content:center;">
      <span style="font-weight:800; color:{BLACK}; font-size:22px;">FHSU</span>
    </div>
    <div>
      <div class="big-title">Fort Hays State University — Placement Dashboard</div>
      <div class="sub-title">Placement analysis, visualizations, and predictive insights for student outcomes</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# -----------------------
# Sidebar (filters)
# -----------------------
st.sidebar.header("Filters & Controls")
colleges = sorted(df["College_ID"].unique().tolist())
selected_colleges = st.sidebar.multiselect("Select College(s)", options=colleges, default=colleges[:6])

intern_opts = sorted(df["Internship_Experience"].unique().tolist())
selected_intern = st.sidebar.multiselect("Internship Experience", options=intern_opts, default=intern_opts)

placement_opts = sorted(df["Placement"].unique().tolist())
selected_placement = st.sidebar.multiselect("Placement Outcome", options=placement_opts, default=placement_opts)

min_cgpa, max_cgpa = float(df["CGPA"].min()), float(df["CGPA"].max())
cgpa_range = st.sidebar.slider("CGPA range", min_value=round(min_cgpa, 2), max_value=round(max_cgpa, 2),
                               value=(round(min_cgpa, 2), round(max_cgpa, 2)), step=0.01)

min_iq, max_iq = int(df["IQ"].min()), int(df["IQ"].max())
iq_range = st.sidebar.slider("IQ range", min_value=min_iq, max_value=max_iq, value=(min_iq, max_iq))

min_proj, max_proj = int(df["Projects_Completed"].min()), int(df["Projects_Completed"].max())
proj_range = st.sidebar.slider("Projects Completed", min_value=min_proj, max_value=max_proj, value=(min_proj, max_proj))

# Apply filters
filtered = df[
    (df["College_ID"].isin(selected_colleges)) &
    (df["Internship_Experience"].isin(selected_intern)) &
    (df["Placement"].isin(selected_placement)) &
    (df["CGPA"] >= cgpa_range[0]) & (df["CGPA"] <= cgpa_range[1]) &
    (df["IQ"] >= iq_range[0]) & (df["IQ"] <= iq_range[1]) &
    (df["Projects_Completed"] >= proj_range[0]) & (df["Projects_Completed"] <= proj_range[1])
].copy()

# Basic stats
total_students = len(filtered)
placement_counts = filtered["Placement"].value_counts()
placement_rate = (placement_counts.get("Yes", 0) / total_students) if total_students else 0

# -----------------------
# Tabs
# -----------------------
tabs = st.tabs(["Overview", "Academics", "Experience", "Predictive Insights"])

# -----------------------
# Overview
# -----------------------
with tabs[0]:
    st.subheader("Overview & Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Students (filtered)", total_students)
    col2.metric("Placement Rate", f"{placement_rate:.1%}")
    col3.metric("Avg CGPA", f"{filtered['CGPA'].mean():.2f}" if total_students else "—")
    col4.metric("Avg IQ", f"{filtered['IQ'].mean():.1f}" if total_students else "—")

    st.markdown("#### Placement distribution")
    if total_students:
        pie = px.pie(filtered, names="Placement", hole=0.35,
                     color="Placement", color_discrete_map={"Yes": GOLD, "No": "lightgray"})
        pie.update_traces(textinfo="percent+label")
        st.plotly_chart(pie, use_container_width=True)
    else:
        st.info("No data for the selected filters.")

    st.markdown("#### Students by College (top 20)")
    top_colleges = filtered["College_ID"].value_counts().nlargest(20).reset_index()
    top_colleges.columns = ["College_ID", "Count"]
    bar = px.bar(top_colleges, x="College_ID", y="Count",
                 title="Top 20 Colleges by Student Count",
                 color="Count", color_continuous_scale=px.colors.sequential.Greys)
    bar.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(bar, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Quick Table: sample of filtered students")
    st.dataframe(filtered.head(100))

# -----------------------
# Academics
# -----------------------
with tabs[1]:
    st.subheader("Academics: Distribution & Relationships")
    hist_cols = st.columns(2)
    with hist_cols[0]:
        st.markdown("**IQ distribution**")
        st.plotly_chart(px.histogram(filtered, x="IQ", nbins=30, marginal="box",
                                     color_discrete_sequence=[GOLD]), use_container_width=True)
    with hist_cols[1]:
        st.markdown("**CGPA distribution**")
        st.plotly_chart(px.histogram(filtered, x="CGPA", nbins=30, marginal="box",
                                     color_discrete_sequence=[GOLD]), use_container_width=True)

    st.markdown("#### Boxplots: CGPA by Placement")
    box = px.box(filtered, x="Placement", y="CGPA", points="all",
                 color="Placement", color_discrete_map={"Yes": GOLD, "No": "lightgray"})
    st.plotly_chart(box, use_container_width=True)

    st.markdown("#### Correlation heatmap (numeric features)")
    numeric_cols = filtered.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        corr = filtered[numeric_cols].corr()
        heatmap = go.Figure(data=go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.columns,
            colorscale=[[0, 'black'], [1, GOLD]], zmin=-1, zmax=1))
        heatmap.update_layout(title="Correlation Heatmap (numeric features)")
        st.plotly_chart(heatmap, use_container_width=True)

# -----------------------
# Experience
# -----------------------
with tabs[2]:
    st.subheader("Internship, Projects & Skills")
    internship_summary = filtered.groupby("Internship_Experience")["Placement"].value_counts().unstack(fill_value=0)
    internship_summary["Total"] = internship_summary.sum(axis=1)
    internship_summary["Placement_Rate"] = internship_summary.get("Yes", 0) / internship_summary["Total"]
    internship_summary = internship_summary.reset_index()
    fig_intern = px.bar(internship_summary, x="Internship_Experience", y="Placement_Rate",
                        text=internship_summary["Placement_Rate"].apply(lambda x: f"{x:.1%}"))
    fig_intern.update_traces(marker_color=GOLD)
    st.plotly_chart(fig_intern, use_container_width=True)

    proj_summary = filtered.groupby("Projects_Completed")["Placement"].value_counts().unstack(fill_value=0)
    proj_summary["Total"] = proj_summary.sum(axis=1)
    proj_summary["Placement_Rate"] = proj_summary.get("Yes", 0) / proj_summary["Total"]
    proj_summary = proj_summary.reset_index()
    fig_proj = px.bar(proj_summary, x="Projects_Completed", y="Placement_Rate",
                      text=proj_summary["Placement_Rate"].apply(lambda x: f"{x:.1%}"))
    fig_proj.update_traces(marker_color=GOLD)
    st.plotly_chart(fig_proj, use_container_width=True)

    if "Extra_Curricular_Score" in filtered.columns and "Communication_Skills" in filtered.columns:
        scatter = px.scatter(filtered, x="Extra_Curricular_Score", y="Communication_Skills",
                             color="Placement", color_discrete_map={"Yes": GOLD, "No": "lightgray"})
        st.plotly_chart(scatter, use_container_width=True)

# -----------------------
# Predictive Insights
# -----------------------
with tabs[3]:
    st.subheader("Predictive Insights: Logistic Regression")
    model_df = filtered.copy()
    if model_df.empty:
        st.info("No rows after filtering to train a model.")
    else:
        model_df = model_df.dropna().reset_index(drop=True)
        y = (model_df["Placement"] == "Yes").astype(int)
        feature_cols = ["IQ", "Prev_Sem_Result", "CGPA", "Academic_Performance",
                        "Extra_Curricular_Score", "Communication_Skills", "Projects_Completed"]
        X = model_df[feature_cols].astype(float)
        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)
        pipeline = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        mcol1.metric("Accuracy", f"{acc:.3f}")
        mcol2.metric("Precision", f"{prec:.3f}")
        mcol3.metric("Recall", f"{rec:.3f}")
        mcol4.metric("ROC AUC", f"{auc:.3f}")

        st.markdown("#### Classification report")
        st.text(classification_report(y_test, y_pred, zero_division=0))

        cm = confusion_matrix(y_test, y_pred)
        cm_fig = go.Figure(data=go.Heatmap(z=cm,
                                           x=["Pred_No", "Pred_Yes"], y=["Actual_No", "Actual_Yes"],
                                           colorscale=[[0, 'lightgray'], [1, GOLD]], showscale=False))
        st.plotly_chart(cm_fig, use_container_width=True)

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_fig = go.Figure()
        roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC", line=dict(color=GOLD)))
        roc_fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Random",
                                     line=dict(color="lightgray", dash="dash")))
        st.plotly_chart(roc_fig, use_container_width=True)

        coef = pipeline.named_steps["clf"].coef_[0]
        importance = coef * pipeline.named_steps["scaler"].scale_
        fi = pd.DataFrame({"feature": feature_cols, "importance": np.abs(importance)})
        fi_fig = px.bar(fi.sort_values("importance"), x="importance", y="feature", orientation="h")
        fi_fig.update_traces(marker_color=GOLD)
        st.plotly_chart(fi_fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(f"<div style='text-align:center;color:#333;margin-bottom:30px;'>Made for Fort Hays State University — themed in <strong style='color:{GOLD}'>gold</strong> & <strong>black</strong>.</div>", unsafe_allow_html=True)
