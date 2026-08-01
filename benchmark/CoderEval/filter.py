import json

json_path = "codereval.json"
jsonl_path = "codereval.jsonl"
output_path = "codereval_filtered.json"

jsonl_ids = set()
with open(jsonl_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "question_id" in obj:
            jsonl_ids.add(obj["question_id"])

print(f"jsonl 中共有 {len(jsonl_ids)} 个 question_id")


with open(json_path, "r", encoding="utf-8") as f:
    json_data = json.load(f)["RECORDS"]


original_count = len(json_data)
filtered = [
    item for item in json_data
    if isinstance(item, dict) and item.get("_id") in jsonl_ids
]
filtered_count = len(filtered)


with open(output_path, "w", encoding="utf-8") as f:
    json.dump(filtered, f, ensure_ascii=False, indent=2)

print("过滤完成")
print("原始数量：", original_count)
print("保留数量：", filtered_count)
print("输出文件：", output_path)
