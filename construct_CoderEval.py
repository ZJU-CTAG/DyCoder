import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from repo_management.get_repo_structure import get_codereval_structure_from_scratch

# ====== 调试开关 ======
SERIAL = False  # True: 串行调试模式 | False: 并行模式
# ======================

def load_json(filepath):
    return json.load(open(filepath, "r"))

def load_jsonl(filepath):
    with open(filepath, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file]

def process_case(case):
    project_name = case['project'].replace('/', '---')
    project_dir = case['project']
    target_file = case['file_path']
    target_file_content = case['file_content']
    if "neo4j" in project_name:
        target_file = "src/" + target_file
    namespace = case['_id']
    json_file_path = f"./repo_structures_CoderEval/{namespace}.json"

    if os.path.exists(json_file_path):
        return f"文件 {json_file_path} 已存在，跳过该实例。"

    # try:
    d = get_codereval_structure_from_scratch(
    repo_dir=project_dir,
    project_name=project_name,
    ns=namespace,
    target_file=target_file,
    target_function_name=case["name"],   # 核心改动：用 name 字段
    target_file_content=target_file_content,
    repo_playground="playground"
)


    dir_path = os.path.dirname(json_file_path)
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path, exist_ok=True)

    with open(json_file_path, "w", encoding="utf-8") as json_file:
        json.dump(d, json_file, indent=4, ensure_ascii=False)

    return f"已保存 {json_file_path}"
    # except Exception as e:
    #     return f"处理 {namespace} 出错: {e}"

if __name__ == "__main__":
    print("加载数据")
    bench_data = load_json("./benchmark/CoderEval/codereval.json")

    print(f"数据条数: {len(bench_data)}")

    # ========= 串行模式 =========
    if SERIAL:
        print("当前为：串行调试模式")
        for i, case in enumerate(bench_data):
            print(f"\n处理第 {i+1}/{len(bench_data)} 条：{case.get('_id')}")
            result = process_case(case)
            print(result)

    # ========= 并行模式 =========
    else:
        max_workers = 128
        print(f"当前为：并行模式，使用 {max_workers} 个进程")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_case, case) for case in bench_data]

            for future in as_completed(futures):
                print(future.result())

    print("全部处理完成。")
