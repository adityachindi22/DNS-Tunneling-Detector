
from flask import Flask, render_template, request, send_file, redirect
import pandas as pd
import joblib
import io
import json
import os
import sqlite3
from datetime import datetime
import csv
import time

app = Flask(__name__)
SERVER_START_TIME = time.time()
@app.route("/health")
def health():
    return {
        "status": "online",
        "message": "DNS GUARD server is running",
        "uptime_seconds": int(time.time() - SERVER_START_TIME)
    }

# Detection History Database

DATABASE = "models/detection_history.db"


def init_db():
    conn = sqlite3.connect(DATABASE)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            total_records INTEGER,
            benign_count INTEGER,
            malicious_count INTEGER,
            analysis_time TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_history(filename, total, benign, malicious):
    conn = sqlite3.connect(DATABASE)

    conn.execute("""
        INSERT INTO detection_history
        (filename, total_records, benign_count,
         malicious_count, analysis_time)
        VALUES (?, ?, ?, ?, ?)
    """, (
        filename,
        total,
        benign,
        malicious,
        datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")
    ))

    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row

    history = conn.execute("""
        SELECT * FROM detection_history
        ORDER BY id DESC
    """).fetchall()

    conn.close()

    return history


init_db()

MODEL_PATH = "models/dns_model.pkl"
METRICS_PATH = "models/model_metrics.json"
CONFUSION_PATH = "models/confusion_matrix.json"

model = joblib.load(MODEL_PATH)

with open(METRICS_PATH, "r") as file:
    model_metrics = json.load(file)

with open(CONFUSION_PATH, "r") as file:
    confusion_data = json.load(file)

FEATURES = list(model.feature_names_in_)

# Load feature importance data
feature_data = pd.read_csv("models/feature_importance.csv")

# Select top 10 important features
top_features = feature_data.nlargest(10, "Importance")

feature_labels = top_features["Feature"].tolist()
feature_values = (
    top_features["Importance"] * 100
).round(2).tolist()

@app.route("/")
def home():
    return render_template(
        "index.html",
        model_metrics=model_metrics,
        confusion_data=confusion_data,
        feature_labels=feature_labels,
feature_values=feature_values
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = {}

        for feature in FEATURES:
            value = request.form.get(feature)

            if value is None or value.strip() == "":
                return "Please enter all required feature values.", 400

            features[feature] = float(value)

        input_data = pd.DataFrame([features])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        confidence = max(probabilities) * 100

        result = (
            "Malicious Traffic"
            if prediction == 1
            else "Benign Traffic"
        )

        return render_template(
            "index.html",
            prediction=result,
            confidence=round(confidence, 2),
    model_metrics=model_metrics,
    confusion_data=confusion_data,
    feature_labels=feature_labels,
feature_values=feature_values
        )

    except ValueError:
        return "Please enter valid numerical values.", 400

    except Exception as e:
        return f"Prediction error: {str(e)}", 500


@app.route("/upload", methods=["POST"])
def upload():
    try:
        file = request.files.get("file")

        if not file or file.filename == "":
            return "Please select a CSV file.", 400

        if not file.filename.lower().endswith(".csv"):
            return "Only CSV files are allowed.", 400

        data = pd.read_csv(file)

        missing = [f for f in FEATURES if f not in data.columns]

        if missing:
            return "Missing required columns: " + ", ".join(missing), 400

        if data.empty:
            return "The uploaded CSV contains no records.", 400

        input_data = data[FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )

        if input_data.isna().all(axis=1).any():
            return "Some rows contain no valid feature values.", 400

        predictions = model.predict(input_data)
        probabilities = model.predict_proba(input_data)

        data["Prediction"] = [
            "Malicious Traffic" if p == 1 else "Benign Traffic"
            for p in predictions
        ]

        data["Confidence (%)"] = [
            round(max(prob) * 100, 2)
            for prob in probabilities
        ]

        data["Prediction"] = data["Prediction"].astype(str)

        benign_count = int((predictions == 0).sum())
        malicious_count = int((predictions == 1).sum())

                # Save CSV analysis to detection history
        save_history(
            file.filename,
            len(data),
            benign_count,
            malicious_count
        )

        report = data.to_csv(index=False).encode("utf-8")

        
        preview = data.head(100).copy()
        preview.insert(0, "Record No.", range(1, len(preview) + 1))
        preview_records = preview.to_dict(orient="records")

        recent = data.tail(10).copy()
        recent.insert(
            0,
            "Record No.",
            range(len(data) - len(recent) + 1, len(data) + 1)
        )
        recent_records = recent.to_dict(orient="records")

        return render_template(
            "index.html",
            total=len(data),
            benign=benign_count,
            malicious=malicious_count,
            report_available=True,
            report_data=report.decode("utf-8"),
            chart_labels=["Benign Traffic", "Malicious Traffic"],
            chart_values=[benign_count, malicious_count],
            preview_records=preview_records,
            recent_records=recent_records,
            model_metrics=model_metrics,
            confusion_data=confusion_data,
            feature_labels=feature_labels,
feature_values=feature_values
        )

    except Exception as e:
        return f"CSV processing error: {str(e)}", 400


@app.route("/download", methods=["POST"])
def download():
    report_data = request.form.get("report_data", "")

    if not report_data:
        return "No prediction report available.", 400

    return send_file(
        io.BytesIO(report_data.encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="dns_prediction_report.csv"
    )


@app.route("/history")
def history():
    records = get_history()

    total_sessions = len(records)
    total_records = sum(row["total_records"] for row in records)
    total_benign = sum(row["benign_count"] for row in records)
    total_malicious = sum(row["malicious_count"] for row in records)

    return render_template(
        "history.html",
        history=records,
        total_sessions=total_sessions,
        total_records=total_records,
        total_benign=total_benign,
        total_malicious=total_malicious
    )

@app.route("/export-history")
def export_history():
    records = get_history()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "ID",
        "Filename",
        "Total Records",
        "Benign Records",
        "Malicious Records",
        "Analysis Time"
    ])

    for record in records:
        writer.writerow([
            record["id"],
            record["filename"],
            record["total_records"],
            record["benign_count"],
            record["malicious_count"],
            record["analysis_time"]
        ])

    output.seek(0)

    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8-sig")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="detection_history.csv"
    )
@app.route("/clear-history", methods=["POST"])
def clear_history():
    conn = sqlite3.connect(DATABASE)

    conn.execute("DELETE FROM detection_history")

    conn.commit()
    conn.close()

    return redirect("/history")

@app.route("/history/<int:history_id>")
def history_detail(history_id):
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row

    record = conn.execute(
        "SELECT * FROM detection_history WHERE id = ?",
        (history_id,)
    ).fetchone()

    conn.close()

    if record is None:
        return "Detection history record not found.", 404

    total = record["total_records"]
    benign = record["benign_count"]
    malicious = record["malicious_count"]

    benign_percent = round((benign / total) * 100, 2) if total else 0
    malicious_percent = round((malicious / total) * 100, 2) if total else 0

    status = "Malicious Activity Detected" if malicious > 0 else "No Malicious Activity Detected"

    return render_template(
        "history_detail.html",
        record=record,
        benign_percent=benign_percent,
        malicious_percent=malicious_percent,
        status=status
    )
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)