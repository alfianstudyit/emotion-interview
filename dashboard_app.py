# dashboard.py
import streamlit as st
import pandas as pd
import glob
import os

OUTPUT_DIR = "sessions"   # folder CSV capture

st.title("Dashboard Emotion Interview")

# pilih file CSV
csv_files = glob.glob(os.path.join(OUTPUT_DIR, "*.csv"))
selected_file = st.selectbox("Pilih sesi peserta", csv_files)

if selected_file:
    df = pd.read_csv(selected_file)

    # tampilkan nama peserta
    if "participant" in df.columns:
        participant_name = df["participant"].iloc[0]
        st.subheader(f"Peserta: {participant_name}")

    # summary emosi
    st.write("Ringkasan Emosi:")
    st.dataframe(df)

    # hitung frekuensi emosi
    freq = df['emotion'].value_counts()
    st.bar_chart(freq)

    # timeline emosi
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    timeline = df.groupby('timestamp')['emotion'].apply(lambda x: x.mode()[0])
    st.line_chart(timeline.map(lambda x: x if x != "NoFace" else None))
