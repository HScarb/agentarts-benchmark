import pandas as pd
import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input_path", type=str, default="memobase_eval.json")
args = parser.parse_args()

categories = ["single_hop", "temporal", "multi_hop", "open_domain"]
with open(args.input_path, "r") as f:
    data = json.load(f)

all_items = []
for key in data:
    all_items.extend(data[key])

df = pd.DataFrame(all_items)
df["category"] = pd.to_numeric(df["category"])

result = (
    df.groupby("category")
    .agg({"bleu_score": "mean", "f1_score": "mean", "llm_score": "mean"})
    .round(4)
)

result["count"] = df.groupby("category").size()
result["type"] = result.index.map(lambda x: categories[x - 1])
print("Mean Scores Per Category:")
print(result)

overall_means = df.agg(
    {"bleu_score": "mean", "f1_score": "mean", "llm_score": "mean"}
).round(4)

print("\nOverall Mean Scores:")
print(overall_means)
