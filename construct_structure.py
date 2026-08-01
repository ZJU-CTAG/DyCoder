import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from repo_management.get_repo_structure import get_project_structure_from_scratch

def load_jsonl(filepath):
    with open(filepath, "r") as file:
        return [json.loads(line) for line in file]

def process_case(case):
    project_name = case['project_path']
    target_file = case['completion_path'].replace(project_name + "/", '')
    namespace = case['namespace']
    target_function_name = namespace.split('.')[-1]
    json_file_path = f"./repo_structures/{namespace}.json"

    # 检查文件是否存在
    if os.path.exists(json_file_path):
        return f"文件 {json_file_path} 已存在，跳过该实例。"

    try:
        d = get_project_structure_from_scratch(
            project_name, namespace, target_file, target_function_name, "playground"
        )

        dir_path = os.path.dirname(json_file_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)

        with open(json_file_path, "w", encoding="utf-8") as json_file:
            json.dump(d, json_file, indent=4, ensure_ascii=False)

        return f"已保存 {json_file_path}"
    except Exception as e:
        return f"处理 {namespace} 出错: {e}"

if __name__ == "__main__":
    print("加载数据")
    bench_data = load_jsonl("./benchmark/DevEval/data.jsonl")

    # 控制并发进程数，例如 8
    max_workers = min(8, os.cpu_count() or 4)

    print(f"开始并行处理，使用 {max_workers} 个进程...")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_case, case) for case in bench_data]

        for future in as_completed(futures):
            print(future.result())

    print("全部处理完成。")
