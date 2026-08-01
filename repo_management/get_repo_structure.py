import argparse
import ast
import json
import os
import subprocess
import uuid

import pandas as pd
from tqdm import tqdm

DEV_EVAL_PREFIX = "benchmark/DevEval/Source_Code"
CODER_EVAL_PREFIX = "benchmark/CoderEval/Source_Code"

def get_project_structure_from_scratch(
    repo_dir,
    ns,
    target_file,
    target_function_name,
    repo_playground,
    dataset_name="DevEval"
):
    # Generate a temporary folder and add uuid to avoid collision
    repo_playground = os.path.join(repo_playground, str(uuid.uuid4()))

    # assert playground doesn't exist
    assert not os.path.exists(repo_playground), f"{repo_playground} already exists"

    # create playground
    os.makedirs(repo_playground, exist_ok=True)

    # copy repo to playground
    subprocess.run(
        ["cp", "-r", os.path.join(DEV_EVAL_PREFIX, repo_dir), repo_playground],
        check=True
    )

    if dataset_name != "DevEval":
        raise ValueError("Only support DevEval for now")

    repo_root = os.path.join(repo_playground, repo_dir.split("/")[-1])
    target_path = os.path.join(repo_root, target_file)

    if not os.path.exists(target_path):
        structure = create_structure(repo_root)
        subprocess.run(["rm", "-rf", repo_root], check=True)
        return {
            "repo_dir": repo_dir,
            "structure": structure,
            "namespace": ns,
        }

    with open(target_path, "r", encoding="utf-8") as f:
        content = f.read()

    try:
        tree = ast.parse(content)
    except Exception as e:
        subprocess.run(["rm", "-rf", repo_root], check=True)
        raise RuntimeError(f"AST 解析失败: {target_path}, 错误: {e}")

    lines = content.splitlines()

    target_start = None
    target_end = None

    # 支持 ClassName.func 的写法
    if "." in target_function_name:
        class_name, func_name = target_function_name.split(".", 1)
    else:
        class_name, func_name = None, target_function_name

    def get_func_span(func_node: ast.AST):
        start = func_node.lineno
        decorator_list = getattr(func_node, "decorator_list", [])
        if decorator_list:
            deco_lines = [
                d.lineno for d in decorator_list
                if hasattr(d, "lineno")
            ]
            if deco_lines:
                start = min(start, min(deco_lines))
        end = func_node.end_lineno
        return start, end

    # 在当前文件 tree 中找目标函数
    for node in ast.walk(tree):
        # 顶层函数
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and class_name is None:
            if node.name == func_name:
                target_start, target_end = get_func_span(node)
                break

        # 类方法
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == func_name:
                    target_start, target_end = get_func_span(child)
                    break

    # 如果没找到目标函数，直接构建结构并返回
    if target_start is None or target_end is None:
        structure = create_structure(repo_root)
        subprocess.run(["rm", "-rf", repo_root], check=True)
        return {
            "repo_dir": repo_dir,
            "structure": structure,
            "namespace": ns,
        }

    # 删除对应行（1-based → 0-based）
    mask_indices = set(range(target_start - 1, target_end))

    new_lines = [
        line for i, line in enumerate(lines)
        if i not in mask_indices
    ]

    with open(target_path, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines))

    # 构建 structure
    structure = create_structure(repo_root)

    # 清理
    subprocess.run(["rm", "-rf", repo_root], check=True)

    return {
        "repo_dir": repo_dir,
        "structure": structure,
        "namespace": ns,
    }

def get_codereval_structure_from_scratch(
    repo_dir,
    project_name,
    ns,
    target_file,
    target_function_name,
    target_file_content,
    repo_playground,
    dataset_name="CoderEval"
):
    # Generate a temporary folder
    repo_playground = os.path.join(repo_playground, str(uuid.uuid4()))

    # assert playground doesn't exist
    assert not os.path.exists(repo_playground), f"{repo_playground} already exists"

    # create playground
    os.makedirs(repo_playground, exist_ok=True)

    # copy repo to playground
    subprocess.run(
        ["cp", "-r", os.path.join(CODER_EVAL_PREFIX, project_name), repo_playground],
        check=True
    )

    if dataset_name != "CoderEval":
        raise ValueError("Only support CoderEval for now")

    repo_root = os.path.join(repo_playground, project_name)
    target_path = os.path.join(repo_root, target_file)

    # 确保目录存在
    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    # 无论文件是否存在，都用 target_file_content 覆盖
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(target_file_content)

    # 用新内容做 AST 解析
    try:
        tree = ast.parse(target_file_content)
    except Exception as e:
        subprocess.run(["rm", "-rf", repo_root], check=True)
        raise RuntimeError(f"AST 解析失败: {target_path}, 错误: {e}")

    lines = target_file_content.splitlines()

    target_start = None
    target_end = None

    # 支持 ClassName.func 的写法
    if "." in target_function_name:
        class_name, func_name = target_function_name.split(".", 1)
    else:
        class_name, func_name = None, target_function_name

    def get_func_span(func_node: ast.AST):
        # 起始行要包含装饰器
        start = func_node.lineno
        decorator_list = getattr(func_node, "decorator_list", [])
        if decorator_list:
            deco_lines = [
                d.lineno for d in decorator_list
                if hasattr(d, "lineno")
            ]
            if deco_lines:
                start = min(start, min(deco_lines))
        end = func_node.end_lineno
        return start, end

    # 只在当前文件 tree 里找目标函数
    for node in ast.walk(tree):
        # 顶层函数
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and class_name is None:
            if node.name == func_name:
                target_start, target_end = get_func_span(node)
                break

        # 类方法
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == func_name:
                    target_start, target_end = get_func_span(child)
                    break

    # 如果没找到目标函数，直接构建结构并返回
    if target_start is None or target_end is None:
        structure = create_structure(repo_root)
        subprocess.run(["rm", "-rf", repo_root], check=True)
        return {
            "repo_dir": repo_dir,
            "structure": structure,
            "namespace": ns,
        }

    # 需要删除的行范围：包含装饰器+def 本体
    # target_start / target_end 是 1-based，转成 0-based
    mask_indices = set(range(target_start - 1, target_end))

    # 不再用 "" 覆盖，而是直接删掉这些行
    new_lines = [
        line for i, line in enumerate(lines)
        if i not in mask_indices
    ]

    with open(target_path, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines))

    # 构建 structure
    structure = create_structure(repo_root)

    # 清理
    subprocess.run(["rm", "-rf", repo_root], check=True)

    return {
        "repo_dir": repo_dir,
        "structure": structure,
        "namespace": ns,
    }



def parse_python_file(file_path, file_content=None):
    """Parse a Python file to extract class and function definitions with their line numbers.
    :param file_path: Path to the Python file.
    :return: Class names, function names, and file contents
    """
    if file_content is None:
        try:
            with open(file_path, "r") as file:
                file_content = file.read()
                parsed_data = ast.parse(file_content)
        except Exception as e:  # Catch all types of exceptions
            print(f"Error in file {file_path}: {e}")
            return [], [], ""
    else:
        try:
            parsed_data = ast.parse(file_content)
        except Exception as e:  # Catch all types of exceptions
            print(f"Error in file {file_path}: {e}")
            return [], [], ""

    class_info = []
    function_names = []
    class_methods = set()

    for node in ast.walk(parsed_data):
        if isinstance(node, ast.ClassDef):
            methods = []
            for n in node.body:
                if isinstance(n, ast.FunctionDef):
                    methods.append(
                        {
                            "name": n.name,
                            "start_line": n.lineno,
                            "end_line": n.end_lineno,
                            "text": file_content.splitlines()[
                                n.lineno - 1 : n.end_lineno
                            ],
                        }
                    )
                    class_methods.add(n.name)
            class_info.append(
                {
                    "name": node.name,
                    "start_line": node.lineno,
                    "end_line": node.end_lineno,
                    "text": file_content.splitlines()[
                        node.lineno - 1 : node.end_lineno
                    ],
                    "methods": methods,
                }
            )
        elif isinstance(node, ast.FunctionDef) and not isinstance(
            node, ast.AsyncFunctionDef
        ):
            if node.name not in class_methods:
                function_names.append(
                    {
                        "name": node.name,
                        "start_line": node.lineno,
                        "end_line": node.end_lineno,
                        "text": file_content.splitlines()[
                            node.lineno - 1 : node.end_lineno
                        ],
                    }
                )

    return class_info, function_names, file_content.splitlines()


def create_structure(directory_path):
    """Create the structure of the repository directory by parsing Python files.
    :param directory_path: Path to the repository directory.
    :return: A dictionary representing the structure.
    """
    structure = {}

    for root, _, files in os.walk(directory_path):
        repo_name = os.path.basename(directory_path)
        relative_root = os.path.relpath(root, directory_path)
        if relative_root == ".":
            relative_root = repo_name
        curr_struct = structure
        for part in relative_root.split(os.sep):
            if part not in curr_struct:
                curr_struct[part] = {}
            curr_struct = curr_struct[part]
        for file_name in files:
            if file_name.endswith(".py"):
                file_path = os.path.join(root, file_name)
                class_info, function_names, file_lines = parse_python_file(file_path)
                curr_struct[file_name] = {
                    "classes": class_info,
                    "functions": function_names,
                    "text": file_lines,
                }
            else:
                curr_struct[file_name] = {}

    return structure
