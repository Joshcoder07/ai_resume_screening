import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocess import preprocess_text

def match_resume(resume_text, jobs_path="data/jobs.csv"):
    jobs_df = pd.read_csv(jobs_path)

    jobs_df["processed"] = jobs_df["required_skills"].apply(preprocess_text)
    processed_resume = preprocess_text(resume_text)

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(
        jobs_df["processed"].tolist() + [processed_resume]
    )

    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]
    jobs_df["match_score"] = scores * 100

    return jobs_df.sort_values(by="match_score", ascending=False)