import streamlit as st
import pandas as pd

# Load cleaned dataset (CSV)
@st.cache_data
def load_data():
    return pd.read_csv("diabetic_data_clean.csv")

df = load_data()
st.set_page_config(page_title="Healthcare Analytics", layout="wide")
st.title("🏥 Healthcare Analytics Dashboard")

# Filters
st.header("🔍 Filters")

gender_filter = st.selectbox(
    "Select Gender:",
    options=["All"] + sorted(df["gender"].dropna().unique().tolist()),
    index=0
)

min_age, max_age = int(df["age_mid"].min()), int(df["age_mid"].max())
age_range = st.slider("Select Age Range:", min_age, max_age, (min_age, max_age))

# Apply filters
filtered_df = df.copy()

if gender_filter != "All":
    filtered_df = filtered_df[filtered_df["gender"] == gender_filter]

filtered_df = filtered_df[
    filtered_df["age_mid"].between(age_range[0], age_range[1])
]

# Data Preview
st.subheader(f"📊 Showing {len(filtered_df)} Patients After Filters")
st.dataframe(filtered_df)

# Analytics
st.subheader("📈 Analytics Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Patients", len(filtered_df))

with col2:
    st.metric("Avg Age", round(filtered_df["age_mid"].mean(), 1) if not filtered_df.empty else 0)

with col3:
    readmit_rate = round(filtered_df["readmitted_flag"].mean() * 100, 1) if not filtered_df.empty else 0
    st.metric("Readmission Rate (%)", readmit_rate)

# Charts
st.subheader("📊 Charts")

if not filtered_df.empty:
    st.bar_chart(filtered_df["age_mid"].value_counts().sort_index())
    st.bar_chart(filtered_df.groupby("gender")["readmitted_flag"].mean())
else:
    st.warning("No data available for the selected filters.")
