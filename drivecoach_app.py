import streamlit as st
import pandas as pd
import os
import json
import cv2
import tempfile
import time
import plotly.express as px
from analysis_engine import analyze_video_cognitive, fuse_data, find_insights
from openai import OpenAI

# --- Page Config ---
st.set_page_config(layout="wide", page_title="🚗 DriveCoach Unified App")
st.title("🚗 DriveCoach: All-in-One Performance Debrief")
dw
# --- Helper Functions ---d
def save_uploaded_file(uploaded_file, filename):
    with open(filename, "wb") as f:
        f.write(uploaded_file.read())
    return filename

def run_analysis(video_path, telemetry_path):
    st.info("🔍 Running analysis... please wait...")
    telemetry_df = pd.read_csv(telemetry_path)
    cognitive_df = analyze_video_cognitive(video_path, telemetry_df)
    fused_df = fuse_data(telemetry_path, "cognitive_data.csv")
    insights = find_insights(fused_df)
    st.success("✅ Analysis complete!")
    return fused_df, insights

def display_dashboard(fused_df, insights):
    st.subheader("📊 Key Insights")
    for i in insights:
        st.warning(f"💡 {i}")

    st.subheader("📈 Fused Data Timeline")
    plot_df = fused_df.melt(
        id_vars=['timestamp'],
        value_vars=['speed', 'brake', 'throttle', 'stress', 'fatigue'],
        var_name='Metric',
        value_name='Value'
    )
    fig = px.line(
        plot_df,
        x='timestamp',
        y='Value',
        color='Metric',
        facet_row='Metric',
        title="Fused Telemetry & Cognitive Data"
    )
    fig.update_layout(height=800, showlegend=False)
    fig.update_yaxes(matches=None)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Show Raw Data"):
        st.dataframe(fused_df)

def get_rag_context(df, insights):
    context = "--- START CONTEXT ---\n"
    context += "## Key Insights:\n"
    for ins in insights:
        context += f"- {ins}\n"
    context += "\n## Data Summary:\n"
    context += df[['speed','brake','throttle','stress','fatigue']].describe().to_string()
    context += "\n--- END CONTEXT ---"
    return context

# --- Mode Selection ---
st.sidebar.header("⚙️ Mode Selection")
mode = st.sidebar.radio("Choose Input Mode:", ["🎥 Live Capture", "📂 Upload Files"])

video_file = "session_video.avi"
telemetry_file = "session_telemetry.csv"

# --- LIVE CAPTURE MODE ---
if mode == "🎥 Live Capture":
    st.subheader("🎥 Record a short driving session")
    st.info("Use your webcam to record a short session for testing.")

    # Streamlit's camera input widget
    video_data = st.camera_input("Record yourself (press stop when done)")

    if video_data:
        with open(video_file, "wb") as f:
            f.write(video_data.read())
        st.success("✅ Video recorded and saved!")
        st.warning("Telemetry data will be simulated for this demo session...")

        # Generate fake telemetry for demo
        import random
        import csv
        timestamps = [time.time() + i for i in range(100)]
        with open(telemetry_file, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["timestamp", "speed", "brake", "throttle"])
            for t in timestamps:
                writer.writerow([
                    t,
                    round(random.uniform(30, 90), 2),
                    round(random.uniform(0, 1), 2),
                    round(random.uniform(0.2, 0.9), 2)
                ])
        st.success("✅ Simulated telemetry data generated.")

        if st.button("🚀 Run Analysis"):
            fused_df, insights = run_analysis(video_file, telemetry_file)
            display_dashboard(fused_df, insights)

# --- FILE UPLOAD MODE ---
elif mode == "📂 Upload Files":
    st.subheader("📂 Upload Custom Session Files")
    uploaded_video = st.file_uploader("Upload your driving video (.mp4, .avi)", type=["mp4", "avi"])
    uploaded_csv = st.file_uploader("Upload your telemetry CSV", type=["csv"])

    if uploaded_video and uploaded_csv:
        save_uploaded_file(uploaded_video, video_file)
        save_uploaded_file(uploaded_csv, telemetry_file)
        st.success("✅ Files uploaded successfully!")

        if st.button("🚀 Run Analysis"):
            fused_df, insights = run_analysis(video_file, telemetry_file)
            display_dashboard(fused_df, insights)

# --- AI COACH SECTION ---
st.markdown("---")
st.header("💬 Ask Your AI Coach")

api_key = st.text_input("Enter your OpenAI API key:", type="password")

if api_key:
    query = st.text_input("Ask a question about your performance:", "Why was my stress high?")
    if st.button("Get AI Coach Answer"):
        try:
            client = OpenAI(api_key=api_key)
            if os.path.exists("fused_session_data.csv") and os.path.exists("analysis_report.json"):
                fused_df = pd.read_csv("fused_session_data.csv")
                with open("analysis_report.json") as f:
                    report = json.load(f)
                insights = report.get("insights", [])
                rag_context = get_rag_context(fused_df, insights)
                system_prompt = "You are DriveCoach, an expert AI racing analyst. Base your answers strictly on the context provided."
                user_prompt = f"Here is the context:\n{rag_context}\n\nQuestion: {query}\n\nAnswer:"
                with st.spinner("Thinking..."):
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        temperature=0.2
                    )
                    answer = response.choices[0].message.content
                    st.success(answer)
            else:
                st.error("Please run an analysis first.")
        except Exception as e:
            st.error(f"Error communicating with OpenAI: {e}")
else:
    st.info("🔑 Enter your OpenAI API key above to chat with your AI Coach.")

