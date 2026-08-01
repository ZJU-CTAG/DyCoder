import argparse
import concurrent.futures
import json
import re
import textwrap
import os
import time
from multiprocessing import Lock, Manager

from tqdm import tqdm

from src.generator.SimpleGenerator import SimpleGenerator

from src.util.utils import load_jsonl, setup_logger, load_existing_namespaces, load_json
import tokenize
from io import BytesIO


def generate_instance(
    bug, args, prompt_elements, existing_instance_ids, write_lock=None
):
    if args.dataset == "DevEval":
        namespace = bug["namespace"]
        matches = [x for x in prompt_elements if x["task_id"] == namespace]
        if not matches:
            return
        elements = matches[0]
        requirement = elements["prompt"]

    elif args.dataset == "CoderEval":
        namespace = bug["_id"]
        matches = [x for x in prompt_elements if x["task_id"] == namespace]
        if not matches:
            return
        elements = matches[0]
        requirement = elements["prompt"]

    else:
        exit(-2)

    log_file = os.path.join(
        args.output_folder, "generation_logs", f"{namespace}.log"
    )
    if args.target_id is not None:
        if args.target_id != bug["namespace"]:
            return

    logger = setup_logger(log_file)
    logger.info(f"Processing bug {namespace}")

    if namespace in existing_instance_ids:
        logger.info(f"Skipping existing namespace: {namespace}")
        return


    logger.info(f"================ collecting {namespace} ================")


    gen = SimpleGenerator(
        namespace,
        requirement,
        args.model,
        args.backend,
        logger,
    )

    start_time = time.time()
    model_completion_res, traj = gen.generate(
        temperature=args.temperature,
        num_samples=args.num_samples,
    )
    generate_time = time.time() - start_time


    if args.dataset == "DevEval":
        indent = bug["indent"]
        if write_lock is not None:
            write_lock.acquire()
        with open(args.output_file.replace(".jsonl","_trajs.jsonl"), "a") as f:
            f.write(
                json.dumps(
                    {
                        "namespace": namespace,
                        "traj": traj,
                        "generate_time": generate_time,  # 生成时间
                    }
                )
                + "\n"
            )
        if write_lock is not None:
            write_lock.release()
        for completion in model_completion_res:
            cpt = post_process_completion(completion, indent)
            if write_lock is not None:
                write_lock.acquire()
            with open(args.output_file, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "namespace": namespace,
                            "completion": cpt,
                        }
                    )
                    + "\n"
                )
            if write_lock is not None:
                write_lock.release()
    else:
        if write_lock is not None:
            write_lock.acquire()
        with open(args.output_file.replace(".jsonl","_trajs.jsonl"), "a") as f:
            f.write(
                json.dumps(
                    {
                        "_id": namespace,
                        "traj": traj,
                        "generate_time": generate_time,
                    }
                )
                + "\n"
            )
        if write_lock is not None:
            write_lock.release()
        if write_lock is not None:
            write_lock.acquire()
        with open(args.output_file, "a") as f:
            f.write(
                json.dumps(
                    {
                        "_id": namespace,
                        "generate_results": [normalize_extracted_code(i) for i in model_completion_res],
                    }
                )
                + "\n"
            )
        if write_lock is not None:
            write_lock.release()

def post_process_completion(completion: str, indent: int) -> str:
    if not completion or not completion.strip():
        return ""

    # 统一 tab -> 空格
    completion = completion.replace('\t', '    ').strip("\n")

    lines = completion.splitlines()

    # 先粗找 def 行
    start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("def "):
            start = i
            break

    # 如果没有 def，就整体当函数体处理
    if start is None:
        # 找公共缩进
        min_indent = min(
            (len(l) - len(l.lstrip()) for l in lines if l.strip()),
            default=0
        )
        cleaned = [l[min_indent:] for l in lines]
        indent_str = " " * indent
        return "\n".join(
            indent_str + l if l.strip() else ""
            for l in cleaned
        ).strip("\n")

    # 从 def 开始往后进行 tokenize 解析
    code = "\n".join(lines[start:])

    try:
        tokens = list(tokenize.tokenize(BytesIO(code.encode("utf-8")).readline))[1:]
    except Exception:
        return completion.strip()

    indents = 0
    start_line = None
    end_line = None
    docstring_skipped = False
    find_func = False
    seen_indent = False

    for token in tokens:
        # 找到 def
        if token.type == tokenize.NAME and token.string == "def":
            find_func = True

        # 第一个 INDENT，说明进入函数体
        elif find_func and token.type == tokenize.INDENT:
            indents += 1
            if not seen_indent:
                start_line = token.start[0] - 1
                seen_indent = True

        # 识别并跳过 docstring
        elif seen_indent and not docstring_skipped and token.type == tokenize.STRING:
            if token.start[0] == start_line + 1:
                docstring_skipped = True
                continue

        # DEDENT 回到 0 说明函数结束
        elif find_func and token.type == tokenize.DEDENT:
            indents -= 1
            if indents == 0:
                end_line = token.start[0] - 1
                break

    # 获取函数体
    if start_line is None:
        return ""

    function_lines = code.splitlines()[start_line:end_line]

    # 去公共前导缩进
    min_indent = min(
        (len(l) - len(l.lstrip()) for l in function_lines if l.strip()),
        default=0
    )

    function_lines = [l[min_indent:] if len(l) >= min_indent else l
                      for l in function_lines]

    indent_str = " " * indent
    processed = "\n".join(
        indent_str + l if l.strip() else ""
        for l in function_lines
    )

    return processed.strip("\n")

def normalize_extracted_code(code: str, indent_size: int = 0) -> str:

    code = code.replace('\t', ' ' * indent_size)

    if re.search(r'```.*?\n.*\n```', code, re.DOTALL):
        code = re.findall(r'```.*?\n(.*)\n```', code, re.DOTALL)[-1]

    lines = code.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        return ''

    min_spaces = None
    for line in lines:
        if line.strip():
            spaces = len(line) - len(line.lstrip())
            if min_spaces is None or spaces < min_spaces:
                min_spaces = spaces

    if min_spaces is None:
        min_spaces = 0

    trimmed_lines = [line[min_spaces:] if len(line) > min_spaces else '' for line in lines]

    indent = ' ' * indent_size
    normalized_code = '\n'.join(
        indent + line if line.strip() else ''
        for line in trimmed_lines
    )

    return textwrap.dedent(normalized_code)


def start_gen(args):

    if args.dataset == "DevEval":
        bench_data = load_jsonl("./benchmark/DevEval/data.jsonl")
        prompt_elements = load_jsonl(args.prompt_file)
    elif args.dataset == "CoderEval":
        bench_data = load_json("./benchmark/CoderEval/codereval.json")
        prompt_elements = load_jsonl(args.prompt_file)
    else:
        exit(-1)

    existing_instance_ids = (
        load_existing_namespaces(args.output_file) if args.skip_existing else set()
    )

    if args.num_threads == 1:
        for bug in tqdm(bench_data, colour="MAGENTA"):
            generate_instance(
                bug, args, prompt_elements, existing_instance_ids
            )
    else:
        with Manager() as manager:
            write_lock = manager.Lock()
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.num_threads
            ) as executor:
                futures = [
                    executor.submit(
                        generate_instance,
                        bug,
                        args,
                        prompt_elements,
                        existing_instance_ids,
                        write_lock,
                    )
                    for bug in bench_data
                ]
                for future in tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(bench_data),
                    colour="MAGENTA",
                ):
                    future.result()


def check_valid_args(args):
    assert (
        not os.path.exists(args.output_file) or args.skip_existing
    ), "Output file already exists and not set to skip existing localizations"





def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_folder", type=str, required=True)
    parser.add_argument("--output_file", type=str, default="results.jsonl")
    parser.add_argument("--prompt_file", type=str, default="prompt.jsonl")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument(
        "--num_threads",
        type=int,
        default=1,
        help="Number of threads to use for creating API requests",
    )
    parser.add_argument("--target_id", type=str)
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip localization of instance id's which already contain a localization in the output file.",
    )
    parser.add_argument(
        "--mock", action="store_true", help="Mock run to compute prompt tokens."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-2024-05-13",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="openai",
        choices=["openai", "deepseek", "anthropic", "claude"],
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="DevEval",
        help="Current supported dataset for evaluation",
    )

    args = parser.parse_args()
    args.output_file = os.path.join(args.output_folder, args.output_file)
    check_valid_args(args)

    os.makedirs(os.path.join(args.output_folder, "generation_logs"), exist_ok=True)
    os.makedirs(args.output_folder, exist_ok=True)

    # write the arguments
    with open(f"{args.output_folder}/args.json", "w") as f:
        json.dump(vars(args), f, indent=4)


    start_gen(args)


if __name__ == "__main__":
    main()
