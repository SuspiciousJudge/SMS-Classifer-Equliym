"""
SMS Spam Detection — FastAPI Application
=========================================
Serves a /predict endpoint and a simple web UI for classifying SMS messages.

Usage:
    pip install fastapi uvicorn jinja2
    uvicorn app:app --reload
"""

import os
import sys
import joblib
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import TextFeatures  # noqa: E402 — needed for joblib deserialization


MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")
artifact = joblib.load(MODEL_PATH)
if isinstance(artifact, dict):
    model = artifact["pipeline"]
    THRESHOLD = artifact.get("threshold", 0.5)
else:
    model = artifact
    THRESHOLD = 0.5

app = FastAPI(title="SMS Spam Detector", version="1.0.0")


class SMSRequest(BaseModel):
    message: str


class SMSResponse(BaseModel):
    message: str
    label: str
    probability_ham: float
    probability_spam: float


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SMS Spam Detector</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: #0f172a;
    color: #e2e8f0;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .container {
    width: 100%; max-width: 600px; padding: 2rem;
  }
  h1 {
    font-size: 1.8rem; font-weight: 700; text-align: center;
    margin-bottom: .25rem;
  }
  .subtitle {
    text-align: center; color: #94a3b8; font-size: .95rem;
    margin-bottom: 2rem;
  }
  .card {
    background: #1e293b; border-radius: 12px; padding: 1.75rem;
    box-shadow: 0 4px 24px rgba(0,0,0,.3);
  }
  label { font-weight: 600; font-size: .9rem; color: #94a3b8; }
  textarea {
    width: 100%; margin-top: .5rem; padding: .85rem 1rem;
    border: 1px solid #334155; border-radius: 8px;
    background: #0f172a; color: #e2e8f0; font-size: 1rem;
    resize: vertical; min-height: 100px; outline: none;
    transition: border-color .2s;
  }
  textarea:focus { border-color: #3b82f6; }
  button {
    width: 100%; margin-top: 1rem; padding: .85rem;
    border: none; border-radius: 8px; font-size: 1rem;
    font-weight: 600; cursor: pointer;
    background: #3b82f6; color: #fff;
    transition: background .2s;
  }
  button:hover { background: #2563eb; }
  button:disabled { background: #334155; cursor: wait; }

  .result {
    margin-top: 1.5rem; padding: 1.25rem; border-radius: 8px;
    display: none; animation: fadeIn .3s;
  }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
  .result.ham  { background: rgba(34,197,94,.12); border: 1px solid #22c55e; }
  .result.spam { background: rgba(239,68,68,.12); border: 1px solid #ef4444; }
  .result-label {
    font-size: 1.5rem; font-weight: 700; text-align: center;
    margin-bottom: .75rem;
  }
  .result.ham  .result-label { color: #22c55e; }
  .result.spam .result-label { color: #ef4444; }

  .prob-bar-wrap {
    margin-top: .5rem;
  }
  .prob-row {
    display: flex; align-items: center; gap: .6rem; margin-bottom: .4rem;
    font-size: .85rem;
  }
  .prob-row span:first-child { width: 50px; text-align: right; color: #94a3b8; }
  .prob-track {
    flex: 1; height: 10px; background: #334155; border-radius: 5px; overflow: hidden;
  }
  .prob-fill {
    height: 100%; border-radius: 5px; transition: width .4s ease;
  }
  .prob-fill.ham-fill  { background: #22c55e; }
  .prob-fill.spam-fill { background: #ef4444; }
  .prob-row span:last-child { width: 48px; font-weight: 600; font-size: .85rem; }

  .examples {
    margin-top: 1.5rem; display: flex; flex-wrap: wrap; gap: .5rem;
    justify-content: center;
  }
  .examples button {
    width: auto; padding: .4rem .8rem; font-size: .8rem;
    background: #334155; border-radius: 6px; font-weight: 500;
  }
  .examples button:hover { background: #475569; }

  .api-note {
    text-align: center; margin-top: 1.5rem; font-size: .8rem; color: #64748b;
  }
  .api-note code {
    background: #1e293b; padding: .15rem .4rem; border-radius: 4px;
    font-size: .78rem;
  }
</style>
</head>
<body>
<div class="container">
  <h1>SMS Spam Detector</h1>
  <p class="subtitle">Classify SMS messages as spam or ham using MultinomialNB + TF-IDF</p>

  <div class="card">
    <label for="sms">Enter an SMS message</label>
    <textarea id="sms" placeholder="Type or paste an SMS message here..."></textarea>
    <button id="btn" onclick="classify()">Classify Message</button>

    <div class="result" id="result">
      <div class="result-label" id="result-label"></div>
      <div class="prob-bar-wrap">
        <div class="prob-row">
          <span>Ham</span>
          <div class="prob-track"><div class="prob-fill ham-fill" id="ham-bar"></div></div>
          <span id="ham-pct"></span>
        </div>
        <div class="prob-row">
          <span>Spam</span>
          <div class="prob-track"><div class="prob-fill spam-fill" id="spam-bar"></div></div>
          <span id="spam-pct"></span>
        </div>
      </div>
    </div>

    <div class="examples">
      <button onclick="tryExample(this)">Win a free iPhone now!</button>
      <button onclick="tryExample(this)">Hey, are you free for lunch?</button>
      <button onclick="tryExample(this)">URGENT! Call 09061234567 to claim your prize</button>
      <button onclick="tryExample(this)">Ok I'll be there in 10 mins</button>
    </div>
  </div>

  <p class="api-note">
    API endpoint: <code>POST /predict</code> with JSON body <code>{"message": "..."}</code>
  </p>
</div>

<script>
async function classify() {
  const sms = document.getElementById("sms").value.trim();
  if (!sms) return;
  const btn = document.getElementById("btn");
  btn.disabled = true; btn.textContent = "Classifying...";

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message: sms})
    });
    const data = await res.json();
    const box = document.getElementById("result");
    box.className = "result " + data.label;
    box.style.display = "block";
    document.getElementById("result-label").textContent =
      data.label === "spam" ? "SPAM" : "HAM (Legitimate)";
    document.getElementById("ham-bar").style.width = (data.probability_ham * 100) + "%";
    document.getElementById("spam-bar").style.width = (data.probability_spam * 100) + "%";
    document.getElementById("ham-pct").textContent = (data.probability_ham * 100).toFixed(1) + "%";
    document.getElementById("spam-pct").textContent = (data.probability_spam * 100).toFixed(1) + "%";
  } catch(e) {
    alert("Error: " + e.message);
  }
  btn.disabled = false; btn.textContent = "Classify Message";
}

function tryExample(el) {
  document.getElementById("sms").value = el.textContent;
  classify();
}

document.getElementById("sms").addEventListener("keydown", function(e) {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); classify(); }
});
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_PAGE


@app.post("/predict", response_model=SMSResponse)
async def predict_api(req: SMSRequest):
    message = req.message
    if not message or not message.strip():
        return SMSResponse(
            message=message, label="ham",
            probability_ham=1.0, probability_spam=0.0,
        )
    proba = model.predict_proba([message])[0]
    label = "spam" if proba[1] >= THRESHOLD else "ham"
    return SMSResponse(
        message=message,
        label=label,
        probability_ham=round(float(proba[0]), 4),
        probability_spam=round(float(proba[1]), 4),
    )
