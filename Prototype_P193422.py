
from flask import Flask, request, jsonify, render_template_string
import re
import random
import numpy as np

app = Flask(__name__)


PHISHING_SIGNALS = {
    "critical": [
        "verify your account", "suspended", "click here to confirm",
        "unusual login", "your account will be", "update your payment",
        "confirm your details", "verify immediately", "account locked",
        "security alert", "limited access", "restore your access",
        "your password will expire", "unauthorized access",
        "provide your banking", "bank account number", "credit card details",
        "claim your prize", "you have won", "congratulations you",
        "free gift card", "act now", "urgent action required",
        "final warning", "will be closed", "will be terminated",
    ],
    "high": [
        "urgent", "immediately", "verify", "confirm", "suspended",
        "click here", "limited time", "expires", "locked", "warning",
        "prize", "won", "claim", "reward", "free", "bitcoin",
        "password", "login", "paypal", "apple id", "microsoft account",
        "hsbc", "barclays", "lloyds", "natwest", "amazon",
        "bit.ly", "tinyurl", "goo.gl", "ow.ly",
        "192.168", "http://", "0800", "call now",
    ],
    "medium": [
        "account", "payment", "invoice", "subscription", "billing",
        "security", "update", "expire", "renew", "access",
        "bank", "card", "refund", "tax", "irs", "hmrc",
    ],
    "legitimate": [
        "meeting", "agenda", "team", "regards", "sincerely",
        "please find attached", "quarterly", "newsletter", "reminder",
        "schedule", "feedback", "project", "report", "itinerary",
        "best wishes", "kind regards", "looking forward",
        "office", "department", "colleague", "conference",
        "your order has been dispatched", "tracking number",
        "thank you for your purchase",
    ],
}

def extract_features(text):
    t = text.lower()
    score = 0
    signals_found = []

    for phrase in PHISHING_SIGNALS["critical"]:
        if phrase in t:
            score += 35
            signals_found.append(("🔴 Critical", phrase))

    for word in PHISHING_SIGNALS["high"]:
        if word in t:
            score += 12
            signals_found.append(("🟠 High risk", word))

    for word in PHISHING_SIGNALS["medium"]:
        if word in t:
            score += 5

    for phrase in PHISHING_SIGNALS["legitimate"]:
        if phrase in t:
            score -= 20
            signals_found.append(("🟢 Legit signal", phrase))

    # URL/IP checks
    if re.search(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', t):
        score += 30
        signals_found.append(("🔴 Critical", "IP address in email"))
    if re.search(r'bit\.ly|tinyurl|goo\.gl|ow\.ly|t\.co', t):
        score += 25
        signals_found.append(("🔴 Critical", "URL shortener detected"))
    if t.count('http') > 3:
        score += 20
        signals_found.append(("🟠 High risk", "Multiple URLs (suspicious count)"))


    exclaim = text.count('!')
    if exclaim > 2:
        score += exclaim * 4
        signals_found.append(("🟠 High risk", f"{exclaim} exclamation marks"))


    caps_words = len(re.findall(r'\b[A-Z]{4,}\b', text))
    if caps_words > 2:
        score += caps_words * 3
        signals_found.append(("🟠 High risk", f"{caps_words} ALL-CAPS words"))


    confidence = min(max(score, 0), 100)


    seen = set()
    unique_signals = []
    for level, phrase in signals_found:
        if phrase not in seen:
            seen.add(phrase)
            unique_signals.append((level, phrase))
    unique_signals = unique_signals[:6]

    return confidence, unique_signals


def classify(text):
    if not text or len(text.strip()) < 10:
        return None

    confidence, signals = extract_features(text)

    if confidence >= 55:
        verdict = "PHISHING"
        risk = "HIGH" if confidence >= 75 else "MEDIUM"
    elif confidence >= 30:
        verdict = "SUSPICIOUS"
        risk = "MEDIUM"
    else:
        verdict = "LEGITIMATE"
        risk = "LOW"


    display_conf = confidence if verdict != "LEGITIMATE" else 100 - confidence

    return {
        "verdict": verdict,
        "risk": risk,
        "confidence": round(display_conf),
        "raw_score": confidence,
        "signals": signals,
    }



HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Phishing Email Detector</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', Arial, sans-serif;
      background: #0D1B2A;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 30px 16px;
      color: #e2e8f0;
    }
    .header {
      text-align: center;
      margin-bottom: 30px;
    }
    .header h1 {
      font-size: 2rem;
      font-weight: 700;
      color: #00B4D8;
      letter-spacing: 1px;
    }
    .header p {
      color: #94a3b8;
      font-size: 0.95rem;
      margin-top: 6px;
    }
    .badge {
      display: inline-block;
      background: #1B4F8A;
      color: #93c5fd;
      font-size: 0.75rem;
      padding: 3px 10px;
      border-radius: 20px;
      margin-top: 8px;
    }
    .card {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 14px;
      padding: 28px;
      width: 100%;
      max-width: 720px;
      box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    label {
      display: block;
      font-size: 0.88rem;
      font-weight: 600;
      color: #94a3b8;
      text-transform: uppercase;
      letter-spacing: 1px;
      margin-bottom: 10px;
    }
    textarea {
      width: 100%;
      height: 180px;
      background: #0f172a;
      border: 1.5px solid #334155;
      border-radius: 8px;
      color: #e2e8f0;
      font-size: 0.95rem;
      padding: 14px;
      resize: vertical;
      transition: border-color 0.2s;
      font-family: inherit;
    }
    textarea:focus {
      outline: none;
      border-color: #00B4D8;
    }
    textarea::placeholder { color: #475569; }
    .btn-row {
      display: flex;
      gap: 10px;
      margin-top: 16px;
    }
    button {
      flex: 1;
      padding: 13px;
      border: none;
      border-radius: 8px;
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.2s;
    }
    .btn-analyse {
      background: #00B4D8;
      color: #0D1B2A;
    }
    .btn-analyse:hover { background: #0ea5c9; }
    .btn-clear {
      background: #1e3a5f;
      color: #93c5fd;
      flex: 0 0 110px;
    }
    .btn-clear:hover { background: #1e4a7f; }

    /* Result */
    .result { margin-top: 24px; animation: fadeIn 0.35s ease; }
    @keyframes fadeIn { from {opacity:0; transform:translateY(8px)} to {opacity:1; transform:none} }

    .verdict-box {
      border-radius: 10px;
      padding: 20px 24px;
      display: flex;
      align-items: center;
      gap: 18px;
      margin-bottom: 16px;
    }
    .verdict-phishing  { background: #450a0a; border: 1.5px solid #ef4444; }
    .verdict-suspicious{ background: #431407; border: 1.5px solid #f97316; }
    .verdict-legitimate{ background: #052e16; border: 1.5px solid #22c55e; }

    .verdict-icon { font-size: 2.4rem; }
    .verdict-label {
      font-size: 1.5rem;
      font-weight: 800;
      letter-spacing: 1px;
    }
    .phishing-label  { color: #fca5a5; }
    .suspicious-label{ color: #fdba74; }
    .legitimate-label{ color: #86efac; }

    .verdict-sub { font-size: 0.9rem; margin-top: 3px; opacity: 0.8; }

    /* Confidence bar */
    .conf-section { margin-bottom: 16px; }
    .conf-label {
      display: flex;
      justify-content: space-between;
      font-size: 0.82rem;
      color: #94a3b8;
      margin-bottom: 6px;
    }
    .conf-bar {
      height: 10px;
      background: #1e3a5f;
      border-radius: 99px;
      overflow: hidden;
    }
    .conf-fill {
      height: 100%;
      border-radius: 99px;
      transition: width 0.8s ease;
    }
    .fill-phishing  { background: linear-gradient(90deg, #ef4444, #fca5a5); }
    .fill-suspicious{ background: linear-gradient(90deg, #f97316, #fdba74); }
    .fill-legitimate{ background: linear-gradient(90deg, #22c55e, #86efac); }

    /* Signals */
    .signals-title {
      font-size: 0.82rem;
      font-weight: 700;
      color: #94a3b8;
      text-transform: uppercase;
      letter-spacing: 1px;
      margin-bottom: 10px;
    }
    .signal-list { display: flex; flex-direction: column; gap: 6px; }
    .signal-item {
      background: #0f172a;
      border: 1px solid #1e3a5f;
      border-radius: 6px;
      padding: 8px 12px;
      font-size: 0.88rem;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .signal-level { font-size: 0.75rem; color: #64748b; min-width: 100px; }

    /* Examples */
    .examples {
      width: 100%;
      max-width: 720px;
      margin-top: 20px;
    }
    .examples h3 {
      font-size: 0.82rem;
      color: #64748b;
      text-transform: uppercase;
      letter-spacing: 1px;
      margin-bottom: 10px;
    }
    .example-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .example-btn {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 10px 14px;
      color: #94a3b8;
      font-size: 0.82rem;
      cursor: pointer;
      text-align: left;
      transition: all 0.2s;
    }
    .example-btn:hover { border-color: #00B4D8; color: #e2e8f0; background: #1e3a5f; }
    .example-btn span { display: block; font-weight: 700; margin-bottom: 3px; }
    .tag-phishing  { color: #fca5a5; }
    .tag-legitimate{ color: #86efac; }

    .footer {
      margin-top: 30px;
      font-size: 0.78rem;
      color: #334155;
      text-align: center;
    }
  </style>
</head>
<body>

<div class="header">
  <h1>🛡️ Phishing Email Detector</h1>
  <p>AI-Based Detection System Using Machine Learning</p>
  <span class="badge">601IT — Individual Cyber Security Project | CU London | Dhanush Rajendran</span>
</div>

<div class="card">
  <label>Paste Email Content Below</label>
  <textarea id="emailText" placeholder="Paste the email subject and body here...&#10;&#10;e.g. 'Dear customer, your account has been suspended. Click here to verify immediately.'"></textarea>
  <div class="btn-row">
    <button class="btn-analyse" onclick="analyse()">🔍 Analyse Email</button>
    <button class="btn-clear" onclick="clearAll()">Clear</button>
  </div>
  <div id="result"></div>
</div>

<div class="examples">
  <h3>Try These Examples</h3>
  <div class="example-grid">
    <button class="example-btn" onclick="loadExample('phishing1')">
      <span class="tag-phishing">⚠ Phishing</span>
      Bank account suspended — verify now
    </button>
    <button class="example-btn" onclick="loadExample('phishing2')">
      <span class="tag-phishing">⚠ Phishing</span>
      Congratulations! You won a prize
    </button>
    <button class="example-btn" onclick="loadExample('legit1')">
      <span class="tag-legitimate">✓ Legitimate</span>
      Team meeting agenda attached
    </button>
    <button class="example-btn" onclick="loadExample('legit2')">
      <span class="tag-legitimate">✓ Legitimate</span>
      Order dispatched — tracking info
    </button>
  </div>
</div>

<div class="footer">
  Project P193422 &nbsp;|&nbsp; Module 601IT &nbsp;|&nbsp; &nbsp; CU London
</div>

<script>
const examples = {
  phishing1: `URGENT: Your HSBC account has been suspended!

Dear Valued Customer,

We have detected unusual login activity on your account. Your online banking access has been temporarily suspended for security reasons.

You must verify your identity IMMEDIATELY or your account will be permanently closed within 24 hours.

Click here to verify: http://192.168.secure-hsbc-login.com/verify

Please provide your account number, sort code, and password to restore access.

HSBC Security Team`,

  phishing2: `Congratulations! You have won a £500 Amazon Gift Card!

You have been selected as our lucky winner! Claim your FREE prize NOW before it expires!

URGENT: Your reward expires in 24 HOURS!!!

Click the link to claim: http://bit.ly/claim-prize-now

Enter your credit card details to cover the small delivery fee.

Act NOW — limited time offer!!!`,

  legit1: `Hi team,

Please find attached the agenda for Thursday's project meeting at 2pm in the main conference room.

Key items to discuss:
- Q4 project timeline review
- Resource allocation for next quarter
- Feedback on the new deployment process

Please review the attached documents before the meeting and come prepared with your updates.

Kind regards,
Sarah Johnson
Project Manager`,

  legit2: `Dear Dhanush,

Thank you for your recent purchase. Your order #ORD-48291 has been dispatched and is on its way.

Estimated delivery: Friday 3rd April
Tracking number: GB123456789

You can track your parcel using the tracking number above on our website.

If you have any questions about your order, please don't hesitate to contact our customer service team.

Best wishes,
The Delivery Team`
};

function loadExample(key) {
  document.getElementById('emailText').value = examples[key];
  analyse();
}

async function analyse() {
  const text = document.getElementById('emailText').value.trim();
  if (!text) return;

  const res = await fetch('/analyse', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({email: text})
  });
  const data = await res.json();
  renderResult(data);
}

function renderResult(data) {
  const v = data.verdict;
  const c = data.confidence;
  const r = data.risk;

  const icons = {PHISHING:'⚠️', SUSPICIOUS:'⚡', LEGITIMATE:'✅'};
  const vclass = v.toLowerCase();
  const icon = icons[v] || '❓';

  let signalsHtml = '';
  if (data.signals && data.signals.length > 0) {
    signalsHtml = `
      <div class="signals-title">Signals Detected</div>
      <div class="signal-list">
        ${data.signals.map(([level, phrase]) => `
          <div class="signal-item">
            <span class="signal-level">${level}</span>
            <span>"${phrase}"</span>
          </div>
        `).join('')}
      </div>`;
  } else {
    signalsHtml = `<div class="signals-title">No strong phishing signals detected</div>`;
  }

  document.getElementById('result').innerHTML = `
    <div class="result">
      <div class="verdict-box verdict-${vclass}">
        <div class="verdict-icon">${icon}</div>
        <div>
          <div class="verdict-label ${vclass}-label">${v}</div>
          <div class="verdict-sub">Risk Level: ${r} &nbsp;|&nbsp; Confidence: ${c}%</div>
        </div>
      </div>
      <div class="conf-section">
        <div class="conf-label">
          <span>${v === 'LEGITIMATE' ? 'Legitimacy' : 'Phishing'} Confidence</span>
          <span>${c}%</span>
        </div>
        <div class="conf-bar">
          <div class="conf-fill fill-${vclass}" style="width:${c}%"></div>
        </div>
      </div>
      ${signalsHtml}
    </div>`;
}

function clearAll() {
  document.getElementById('emailText').value = '';
  document.getElementById('result').innerHTML = '';
}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/analyse", methods=["POST"])
def analyse():
    data = request.get_json()
    email_text = data.get("email", "")
    result = classify(email_text)
    if result is None:
        return jsonify({"error": "Email too short"}), 400
    return jsonify(result)

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  🛡️  Phishing Email Detector — Starting...")
    print("="*55)
    print("  Open your browser and go to:")
    print("  👉  http://localhost:5000")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)
