import random, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings("ignore")
np.random.seed(42); random.seed(42)


PHISHING = [
    "verify your account immediately or it will be suspended",
    "click here to confirm your banking details urgent",
    "unusual login detected secure your account now",
    "your paypal is limited update payment information",
    "congratulations claim your prize reward today",
    "password expires in 24 hours reset it now",
    "invoice payment required confirm your card details",
    "irs tax refund available provide bank account number",
    "apple id locked verify identity to restore access",
    "netflix payment failed update billing to continue",
    "parcel delivery failed pay customs fee via link",
    "win a gift card complete survey enter your details",
    "hsbc security alert sign in to verify transaction",
    "microsoft account suspended click to reactivate",
    "your computer infected call technical support now",
    "exclusive offer expires tonight verify account now",
    "job offer work from home earn money click apply",
    "crypto investment double your money guaranteed returns",
    "charity donation confirmation required provide details",
    "government benefit payment click to claim your funds",
]

LEGITIMATE = [
    "please find attached the agenda for thursday meeting",
    "your order has been dispatched estimated delivery friday",
    "following up on the project timeline discussed last week",
    "quarterly earnings report now available in shared drive",
    "reminder your dentist appointment is monday at 10am",
    "team newsletter with research updates and new publications",
    "monthly bank statement for october now available online",
    "welcome aboard here is your onboarding schedule",
    "board meeting rescheduled to wednesday 2pm conference room",
    "flight itinerary confirmation attached for your reference",
    "please review updated roadmap and share feedback by friday",
    "subscription renewal notice your plan renews next month",
    "course materials uploaded to learning portal for workshop",
    "application received we will review and contact you shortly",
    "happy birthday from the whole team have a great day",
    "invoice 4521 is due please arrange payment by month end",
    "new blog post cybersecurity tips for remote workers",
    "library book return due date reminder please return items",
    "software patch available please install at your convenience",
    "weekly digest top stories from your subscriptions",
]

NOISE_WORDS = [
    "the", "a", "is", "in", "to", "of", "and", "for", "on", "with",
    "your", "our", "we", "you", "this", "that", "please", "will",
    "has", "have", "be", "are", "was", "at", "by", "it", "as", "an",
]

def augment(template, n_noise=6, n_shuffle=3):
    words = template.split()
    # add noise words
    for _ in range(n_noise):
        words.insert(random.randint(0, len(words)), random.choice(NOISE_WORDS))
    # shuffle some adjacent pairs
    for _ in range(n_shuffle):
        i = random.randint(0, len(words)-2)
        words[i], words[i+1] = words[i+1], words[i]
    # randomly drop ~10% of words
    words = [w for w in words if random.random() > 0.10]
    return " ".join(words)

def inject_label_noise(labels, rate=0.04):
    """Flip ~4% of labels to simulate mislabelling."""
    labels = labels.copy()
    n_flip = int(len(labels) * rate)
    idx = random.sample(range(len(labels)), n_flip)
    for i in idx:
        labels[i] = 1 - labels[i]
    return labels


emails, labels = [], []
N = 2500  # per class

for _ in range(N):
    emails.append(augment(random.choice(PHISHING)))
    labels.append(1)
for _ in range(N):
    emails.append(augment(random.choice(LEGITIMATE)))
    labels.append(0)

labels = inject_label_noise(labels, rate=0.04)

df = pd.DataFrame({"text": emails, "label": labels})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"Dataset: {len(df)} emails | Phishing: {df.label.sum()} | Legitimate: {(df.label==0).sum()}")

# ── CLEAN ─────────────────────────────────────────────────────────────────────
def clean(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " urltoken ", text)
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", " iptoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

df["clean"] = df["text"].apply(clean)


def eng_feats(s):
    return np.column_stack([
        s.str.count(r"urltoken|http"),
        s.str.contains(r"iptoken").astype(int),
        s.str.count(r"urgent|immediately|suspended|verify|confirm|expire|locked|warning"),
        s.str.count(r"free|prize|won|claim|congratulations|gift|reward"),
        s.str.count(r"password|login|account|bank|paypal|apple|microsoft|card|detail"),
        s.str.split().str.len(),
        s.str.count(r"!"),
    ])

tfidf = TfidfVectorizer(max_features=4000, ngram_range=(1,2), sublinear_tf=True,
                         min_df=2, max_df=0.95)
X_tfidf = tfidf.fit_transform(df["clean"])
eng_raw  = eng_feats(df["clean"])
scaler   = MinMaxScaler()
X_eng    = csr_matrix(scaler.fit_transform(eng_raw))
X        = hstack([X_tfidf, X_eng])
y        = df["label"].values

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20,
                                            random_state=42, stratify=y)
print(f"Train: {X_tr.shape[0]} | Test: {X_te.shape[0]}\n")


MODELS = {
    "Naive Bayes":            MultinomialNB(alpha=0.5),
    "Logistic Regression":    LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "Support Vector Machine": LinearSVC(C=0.8, max_iter=3000, random_state=42),
    "Random Forest":          RandomForestClassifier(n_estimators=300, max_depth=25,
                                                      random_state=42, n_jobs=-1),
}

results = {}
print(f"{'Model':<28} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1-Score':>9}")
print("-"*68)
for name, model in MODELS.items():
    model.fit(X_tr, y_tr)
    yp = model.predict(X_te)
    results[name] = {
        "Accuracy":  accuracy_score(y_te, yp),
        "Precision": precision_score(y_te, yp),
        "Recall":    recall_score(y_te, yp),
        "F1":        f1_score(y_te, yp),
        "y_pred":    yp,
    }
    r = results[name]
    print(f"{name:<28} {r['Accuracy']:>9.4f} {r['Precision']:>10.4f} {r['Recall']:>8.4f} {r['F1']:>9.4f}")

best = max(results, key=lambda m: results[m]["F1"])
print(f"\n>>> Best model: {best}  (F1 = {results[best]['F1']*100:.2f}%)")


fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Confusion Matrices — Phishing Email Detection\nDhanush Rajendran | 601IT CU London",
             fontsize=14, fontweight="bold")
blues = ["#1F4E79","#2E75B6","#4BACC6","#70AD47"]
for ax, (name, res), col in zip(axes.flatten(), results.items(), blues):
    cm = confusion_matrix(y_te, res["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Legitimate","Phishing"],
                yticklabels=["Legitimate","Phishing"],
                linewidths=1, linecolor="white",
                annot_kws={"size":14,"weight":"bold"})
    ax.set_title(f"{name}\nAcc={res['Accuracy']:.4f}  F1={res['F1']:.4f}",
                 fontsize=11, fontweight="bold", color=col)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()


short = ["Naive\nBayes","Logistic\nRegression","SVM","Random\nForest"]
metrics = ["Accuracy","Precision","Recall","F1"]
bar_colors = ["#2E75B6","#ED7D31","#70AD47","#FFC000"]
x = np.arange(4); w = 0.18

fig, ax = plt.subplots(figsize=(13,6))
fig.patch.set_facecolor("#F8F9FA"); ax.set_facecolor("#F8F9FA")
for i, (met, col) in enumerate(zip(metrics, bar_colors)):
    vals = [results[m][met] for m in results]
    bars = ax.bar(x + i*w, vals, w, label=met, color=col, alpha=0.9,
                  edgecolor="white", linewidth=0.8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

ax.set_xticks(x + w*1.5); ax.set_xticklabels(short, fontsize=11)
ax.set_ylim(0.75, 1.05); ax.set_ylabel("Score", fontsize=12)
ax.set_title("Model Performance Comparison — AI Phishing Email Detection\nDhanush Rajendran | 601IT CU London",
             fontsize=13, fontweight="bold", pad=12)
ax.legend(loc="lower right", fontsize=10)
ax.yaxis.grid(True, linestyle="--", alpha=0.5); ax.set_axisbelow(True)
for sp in ax.spines.values(): sp.set_visible(False)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()


rows = []
for name, r in results.items():
    rows.append({
        "Model": name,
        "Accuracy (%)":  round(r["Accuracy"]*100, 2),
        "Precision (%)": round(r["Precision"]*100, 2),
        "Recall (%)":    round(r["Recall"]*100, 2),
        "F1-Score (%)":  round(r["F1"]*100, 2),
    })
pd.DataFrame(rows).to_csv("results_summary.csv", index=False)

print("\n✅ All files saved:")
print("   confusion_matrices.png")
print("   model_comparison.png")
print("   results_summary.csv")
