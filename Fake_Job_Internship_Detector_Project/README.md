# Fake Job and Internship Detector

A beginner-friendly Python + Machine Learning project that classifies job-posting text into:
- `0` = lower-risk / non-fraudulent label
- `1` = potentially fraudulent label

It uses TF-IDF text features and Logistic Regression, with a Streamlit web interface.

## Project structure

```text
fake_job_internship_detector/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── sample_jobs.csv
└── model/                 # created after training
```

## Run locally

Python 3.9+ recommended.

### 1. Create and activate a virtual environment (optional but recommended)

Windows:
```bash
python -m venv .venv
.venv\\Scripts\\activate
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train_model.py
```

This creates `model/fake_job_model.joblib`.

### 4. Launch the web app

```bash
streamlit run app.py
```

The app opens in your browser (usually at http://localhost:8501).

## Dataset format

To use a larger dataset, replace `data/sample_jobs.csv` with a CSV containing:

| title | description | fraudulent |
|---|---|---|
| Python Intern | Internship description... | 0 |
| Work from home | Suspicious job description... | 1 |

Labels must be integers: `0` for legitimate and `1` for fraudulent. Keep the label definitions consistent and check the dataset license and permitted use.

A commonly used research dataset is the Employment Scam Aegean Dataset (EMSCAD), available through research/data repositories such as Kaggle. Check its current license, source, and column names before using it; map its fields to the three columns above.

## Important limitations

- The bundled CSV is a tiny, hand-written demonstration dataset, not a representative benchmark.
- Accuracy from this tiny dataset must not be presented as real-world performance.
- The model learns wording patterns, not the true identity or intent of an employer.
- Scammers can write convincing listings; legitimate employers can use unusual wording.
- Never treat this result as proof. Verify the employer using independently found official contact details.
- Never pay a recruiter for a job, share OTPs, banking passwords, or sensitive identity information.

## Suggested improvements for a final-year / college submission

1. Train on a large, licensed, labeled dataset.
2. Use stratified train/validation/test splits and report precision, recall, F1-score, and confusion matrix.
3. Tune the decision threshold based on the cost of false negatives vs false positives.
4. Add company-domain verification and URL reputation checks only through trusted, lawful sources.
5. Save prediction history with user consent and protect personal data.
6. Add multilingual support and test against newly collected scam examples.

## Machine learning workflow

1. Combine job title and description.
2. Split data into training and test sets.
3. Convert text into TF-IDF vectors (unigrams and bigrams).
4. Train Logistic Regression with class balancing.
5. Evaluate on held-out data.
6. Save the trained pipeline and load it in Streamlit.
