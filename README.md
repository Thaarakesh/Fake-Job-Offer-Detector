# 💼 Fake Job Offer Detector

## Project Overview
Students and job seekers across India receive fake job offers on WhatsApp, Telegram, SMS, and email — *"Work from home, earn ₹5,000/day, pay ₹499 registration fee."* This Machine Learning (NLP) project reads a job offer message and predicts whether it is **genuine or fake**, with a risk percentage and the warning signs found.

> ⚠️ This is a learning prototype. Genuine companies never ask for a registration fee. Always verify the job on the company's official website before sharing documents or money.

## App Screenshot

![Fake Job Offer Detector Streamlit app](images/app-screenshot.svg)

## Objectives
- Detect fake job offer messages using the language of the message itself.
- Show a fake-probability risk score instead of just yes/no.
- Explain the warning signs behind every prediction.
- Help students and freshers avoid job scams.

## Warning Signs Checked
- Registration / security / training fee demanded
- Urgent, pressure language ("limited seats", "apply immediately")
- No interview, no experience needed for high pay
- Contact only through WhatsApp / Telegram or a free Gmail address
- Unrealistically high or "guaranteed" salary
- Easy work-from-home money with almost no work described
- No proper application or interview process mentioned

## Dataset
`dataset/job_offers.csv` — **800 synthetic records (400 genuine, 400 fake)**, generated programmatically from varied templates for learning purposes. It is **not** real user data.

Columns: `message_text`, `source_channel`, `salary_mentioned_inr_month`, `fee_asked_inr`, `company_name_present`, `official_email_domain`, `urgent_language`, `spelling_errors`, `contact_type`, `interview_mentioned`, `is_fake`.

The dataset deliberately includes hard cases: polished scams that imitate genuine offers, and informal genuine offers sent over WhatsApp — so the model cannot reach a trivial 100%.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn (TF-IDF + Logistic Regression)
- Matplotlib and Seaborn
- Jupyter Notebook
- Streamlit

## Machine Learning Model
TF-IDF vectorizer (unigrams + bigrams) with a Logistic Regression classifier on the message text, combined with rule-based warning-sign checks for explainability.

Model performance on the held-out test set (20% split):
- Accuracy: **0.900**
- Precision: **0.910**
- Recall: **0.887**
- F1 score: **0.899**
- ROC-AUC: **0.978**
- Confusion matrix: `[[73, 7], [9, 71]]`

## Project Features
1. Synthetic dataset generation with realistic scam/genuine patterns.
2. Exploratory analysis comparing genuine vs fake offers (`fake_job_eda.ipynb`).
3. NLP classification model (TF-IDF + Logistic Regression).
4. Fake-probability risk score with high / suspicious / genuine levels.
5. Human-readable warning signs for every prediction.
6. Interactive Streamlit web application with genuine/scam examples.

## Project Structure
```text
Fake-Job-Offer-Detector/
├── app.py
├── fake_job_eda.ipynb
├── model.py
├── requirements.txt
├── dataset/
│   └── job_offers.csv
└── images/
    └── app-screenshot.svg
```

## How to Run (Windows)
```powershell
git clone https://github.com/Thaarakesh/Fake-Job-Offer-Detector.git
cd Fake-Job-Offer-Detector
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
py model.py
py -m streamlit run app.py
```
Then open http://localhost:8501 in your browser. Try the **Load scam example** and **Load genuine example** buttons.

## Safety Note
- Genuine companies **never** charge a registration, training, or security fee.
- Verify every offer on the company's official careers page.
- Check the recruiter's email domain matches the company.
- Never share Aadhaar, PAN, bank details, or OTPs with an unverified "recruiter".
- If it sounds too good to be true, it usually is.

## Author
**Thaarakesh M** — MSc DSA, Jain School of Science, Bangalore · BSc AI & ML, Sri Krishna Arts and Science College, Coimbatore
GitHub: https://github.com/Thaarakesh · LinkedIn: https://www.linkedin.com/in/thaarakesh-m/
