import pandas as pd

# Load your dataset
df = pd.read_csv("Phishing_Email.csv")

# Rename columns to standard names
df = df.rename(columns={"Email Text": "text", "Email Type": "email_type"})

# Label emails: 1 = phishing, 0 = legitimate
df["label"] = df["email_type"].apply(lambda x: 1 if x == "Phishing Email" else 0)

# Show how many of each type
print("Before balancing:")
print("Phishing emails:", len(df[df["label"] == 1]))
print("Legitimate emails:", len(df[df["label"] == 0]))

# Separate phishing and legitimate
phishing   = df[df["label"] == 1]
legitimate = df[df["label"] == 0]

# Balance to 2500 each
phishing_sample   = phishing.sample(n=2500, random_state=42)
legitimate_sample = legitimate.sample(n=2500, random_state=42)

# Merge and shuffle
balanced = pd.concat([phishing_sample, legitimate_sample])
balanced = balanced[["text", "label"]]
balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Save
balanced.to_csv("clean_dataset.csv", index=False)

# Final check
print("\nAfter balancing:")
print("Total emails:", len(balanced))
print("Phishing emails:", len(balanced[balanced["label"] == 1]))
print("Legitimate emails:", len(balanced[balanced["label"] == 0]))
print("Saved as clean_dataset.csv")