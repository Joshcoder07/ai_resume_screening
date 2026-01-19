from model import match_resume

resume_text = """
BSc IT graduate skilled in Python, SQL, Machine Learning,
Data Analysis, Pandas, NumPy and Statistics.
"""

results = match_resume(resume_text)
print(results[["job_title", "match_score"]])