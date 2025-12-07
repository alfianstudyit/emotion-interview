# generate_report.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from fpdf import FPDF
from datetime import datetime

sns.set()

def plot_timeline(df, out_png):
    # encode emotions to numbers for nice plotting order if perlu
    mapping = {k:i for i,k in enumerate(sorted(df['emotion'].unique()))}
    df['emotion_code'] = df['emotion'].map(mapping)
    df['time'] = pd.to_datetime(df['timestamp'])
    plt.figure(figsize=(10,3))
    plt.plot(df['time'], df['emotion_code'], marker='o', linewidth=0.7, markersize=3)
    plt.yticks(ticks=list(mapping.values()), labels=list(mapping.keys()))
    plt.xlabel("Time")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def plot_pie(df, out_png):
    counts = df['emotion'].value_counts()
    plt.figure(figsize=(6,6))
    counts.plot.pie(autopct='%1.1f%%', startangle=90)
    plt.ylabel("")
    plt.title("Emotion Proportions")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def summarize(df):
    total = len(df)
    counts = df['emotion'].value_counts()
    dominant = counts.idxmax() if not counts.empty else None
    return {"total_samples": total, "dominant_emotion": dominant, "counts": counts.to_dict()}

def create_pdf_report(csv_path, out_pdf=None):
    df = pd.read_csv(csv_path)
    base = os.path.splitext(os.path.basename(csv_path))[0]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if out_pdf is None:
        out_pdf = f"{base}_report_{ts}.pdf"

    os.makedirs("tmp_reports", exist_ok=True)
    timeline_png = os.path.join("tmp_reports", f"{base}_timeline.png")
    pie_png = os.path.join("tmp_reports", f"{base}_pie.png")

    plot_timeline(df, timeline_png)
    plot_pie(df, pie_png)
    stats = summarize(df)

    # Create PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Emotion Session Report", ln=True, align='C')
    pdf.ln(4)
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 8, f"Session file: {os.path.basename(csv_path)}", ln=True)
    pdf.cell(0, 8, f"Total samples: {stats['total_samples']}", ln=True)
    pdf.cell(0, 8, f"Dominant emotion: {stats['dominant_emotion']}", ln=True)
    pdf.ln(6)

    # insert timeline
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0,8, "Timeline", ln=True)
    pdf.image(timeline_png, w=180)
    pdf.ln(6)

    # pie
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0,8, "Emotion Proportions", ln=True)
    pdf.image(pie_png, w=120)
    pdf.ln(6)

    # counts table
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0,8, "Counts:", ln=True)
    pdf.set_font("Arial", '', 11)
    for emo, cnt in stats['counts'].items():
        pdf.cell(0,6, f" - {emo}: {cnt}", ln=True)

    pdf.output(out_pdf)
    print(f"Report saved: {out_pdf}")
    return out_pdf

# quick test cli
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python generate_report.py sessions/session_YYYYMMDD_HHMMSS.csv")
    else:
        create_pdf_report(sys.argv[1])
