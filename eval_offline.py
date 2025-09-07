import pandas as pd
from src.rag import retrieve
df = pd.read_csv("eval/qas.csv")
hits=0
for _, r in df.iterrows():
    docs = retrieve(r["question"])
    ok = any(r["expected_keyword_in_source"].lower() in d.page_content.lower() for d in docs)
    hits += int(ok)
print("Retrieval@k hit-rate:", hits/len(df))
