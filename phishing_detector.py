import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

# --- 1. Sample Dataset (1 = Phishing, 0 = Safe) ---
# You can replace this with a larger CSV dataset using pandas.read_csv()
EMAILS = [
    # Phishing examples
    ("URGENT: Your account has been suspended! Click http://192.168.1.50/verify-login to restore access immediately.", 1),
    ("Action Required: Verify your PayPal password now or your account will be locked: http://paypal-secure-update.com/login", 1),
    ("Congratulations! You won a $1,000 gift card. Claim your prize here: http://free-rewards-now.biz/claim", 1),
    ("Security Alert: Unusual sign-in detected. Confirm your banking credentials at http://bank-alert-verify.net/auth", 1),
    ("Final Notice: Your invoice #88412 is overdue. Download the attachment or pay at http://quick-pay-portal.ru/pay", 1),
    ("Dear Customer, your Microsoft 365 password expires today. Reset immediately: http://ms-login-reset.info", 1),
    ("Your Netflix payment failed. Update your credit card details now: http://netflix-billing-fix.com", 1),
    ("HR Notice: Please review your updated salary bonus by logging in here: http://company-hr-portal.xyz/login", 1),
    ("WARNING: Your mailbox is 99% full! Verify your email to avoid losing messages: http://webmail-upgrade.org", 1),
    ("You have a pending wire transfer of $4,500. Confirm your identity at http://secure-transfer-check.com", 1),
    ("Apple ID Locked: Someone tried to access your account. Unlock now at http://apple-support-verify.co", 1),
    ("IRS Tax Refund Notification: Claim your $1,240 refund by submitting your SSN at http://irs-refund-claim.net", 1),

    # Safe (Legitimate) examples
    ("Hi team, please find the agenda for tomorrow's 10 AM sprint planning meeting attached.", 0),
    ("Thanks for your order! Your package has shipped and will arrive on Thursday.", 0),
    ("Hey Sarah, are we still on for lunch at 12:30 today? Let me know!", 0),
    ("Reminder: The quarterly all-hands meeting starts in 15 minutes in Conference Room B.", 0),
    ("Your monthly bank statement is ready to view when you log in through our official mobile app.", 0),
    ("Hi John, I reviewed your pull request and left a few minor comments on GitHub.", 0),
    ("Welcome to the newsletter! Here are this week's top articles on Python and machine learning.", 0),
    ("Please submit your timesheets by Friday at 5 PM. Have a great weekend!", 0),
    ("Your flight confirmation for booking #AB1234 is enclosed. Check-in opens 24 hours before departure.", 0),
    ("Mom, I'll be home around 7 PM tonight. Do we need anything from the grocery store?", 0),
    ("The project documentation has been updated in the shared drive. Let me know if you have questions.", 0),
    ("Thank you for attending the webinar! Slides and recordings are now available on our website.", 0),
]

SUSPICIOUS_KEYWORDS = [
    "urgent", "verify", "suspended", "password", "click", "immediately",
    "locked", "winner", "prize", "credit card", "ssn", "bank", "confirm",
    "action required", "final notice", "update", "login", "refund"
]


# --- 2. Custom Feature Extractor (URLs, Keywords, Formatting) ---
class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract numerical security features from raw email text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        for text in X:
            lower_text = text.lower()

            # Count URLs
            urls = re.findall(r"https?://\S+|www\.\S+", lower_text)
            url_count = len(urls)

            # Check for raw IP addresses in URLs (common phishing indicator)
            has_ip_url = int(bool(re.search(r"https?://\d{1,3}(?:\.\d{1,3}){3}", lower_text)))

            # Count suspicious urgency/credential keywords
            keyword_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_text)

            # Count exclamation marks and uppercase ratio
            exclamation_count = text.count("!")
            upper_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)

            features.append([
                url_count,
                has_ip_url,
                keyword_count,
                exclamation_count,
                upper_ratio,
            ])
        return np.array(features, dtype=float)


# --- 3. Build & Train the Pipeline ---
def build_and_train_model():
    texts = [email for email, _ in EMAILS]
    labels = [label for _, label in EMAILS]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    # Combine TF-IDF text features with custom URL/keyword features
    combined_features = FeatureUnion([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
        ("custom", Pipeline([
            ("extract", EmailFeatureExtractor()),
            ("scale", StandardScaler()),
        ])),
    ])

    model = Pipeline([
        ("features", combined_features),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    model.fit(X_train, y_train)

    # --- 4. Evaluate Model ---
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("=== Model Evaluation ===")
    print(f"Accuracy: {acc * 100:.2f}%\n")
    print("Confusion Matrix (Rows = Actual, Cols = Predicted):")
    print("                Pred Safe  Pred Phishing")
    print(f"Actual Safe     {cm[0][0]:<10} {cm[0][1]}")
    print(f"Actual Phishing {cm[1][0]:<10} {cm[1][1]}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

    return model


# --- 5. Interactive Classifier ---
def main():
    model = build_and_train_model()

    print("=== Live Email Phishing Detector ===")
    print("Type an email message to classify (or 'quit' to exit).\n")

    while True:
        user_email = input("Enter email text: ").strip()
        if user_email.lower() in ("quit", "exit"):
            print("Exiting.")
            break
        if not user_email:
            continue

        prediction = model.predict([user_email])[0]
        probabilities = model.predict_proba([user_email])[0]
        label = "Phishing" if prediction == 1 else "Safe"
        confidence = probabilities[prediction] * 100

        print(f"-> Prediction: {label} (Confidence: {confidence:.1f}%)\n")


if __name__ == "__main__":
    main()