import argparse
import concurrent.futures
import json
import os
import time
from multiprocessing import Lock, Manager

from tqdm import tqdm

from src.context_collector.Retriever import ContextRetriever
from src.util.preprocess_data import (
    check_contains_valid_loc,
    filter_none_python,
    filter_out_test_files,
    get_repo_structure,
)
from src.util.utils import load_jsonl, setup_logger, load_existing_namespaces, load_json

MAX_RETRIES = 5

def localize_instance(
    bug, args, bench_data, prompt_elements, existing_instance_ids, write_lock=None
):
    if args.dataset == "DevEval":
        namespace = bug["namespace"]
        elements = [x for x in prompt_elements if x["namespace"] == namespace][0]
        completion_path = bug["completion_path"]
        project_path = bug["project_path"]
        requirement = elements["input_code"]
        class_name = elements["class_name"]
        function_name = elements["function_name"]
        target_path = completion_path.replace(project_path, "")
        target_function_name = f"{class_name}:{function_name}" if class_name else function_name,

    elif args.dataset == "CoderEval":
        namespace = bug["_id"]
        elements = [x for x in prompt_elements if x["question_id"] == namespace][0]
        requirement = elements["input"]
        target_path = bug["file_path"]
        target_function_name = f"{bug['package']}.{bug['name']}"

    else:
        exit(-2)


    log_file = os.path.join(
        args.output_folder, "localization_logs", f"{namespace}.log"
    )
    if args.target_id is not None:
        if args.target_id != bug["namespace"]:
            return

    logger = setup_logger(log_file)
    logger.info(f"Processing bug {namespace}")

    if namespace in existing_instance_ids:
        logger.info(f"Skipping existing namespace: {namespace}")
        return

    structure = get_repo_structure(
        namespace
    )

    logger.info(f"================ collecting {namespace} ================")



    filter_none_python(structure)  # some basic filtering steps
    filter_out_test_files(structure)

    found_files = []
    file_traj = []



    fl = ContextRetriever(
        namespace,
        target_path,
        structure,
        requirement,
        target_function_name,
        args.model,
        args.backend,
        logger,
    )

    def load_file_func(output_file, ns=None):
        file_locations = []

        with open(output_file, "r") as rf:
            for line in rf:
                data = json.loads(line)
                if data.get("namespace") == ns:
                    file_locations = data.get("found_files", [])
                    break  # 找到匹配的 instance_id 后退出循环

        return file_locations

    if args.file_level:
        start_time = time.time()
        found_files, additional_artifact_loc_file, file_traj = fl.file_localize_with_g(
            mock=args.mock
        )
        generate_time = time.time() - start_time

        if write_lock is not None:
            write_lock.acquire()
        with open(args.output_file, "a") as f:
            f.write(
                json.dumps(
                    {
                        "namespace": namespace,
                        "found_files": found_files,
                        "file_traj": file_traj,
                        "file_time": generate_time
                    }
                )
                + "\n"
            )
        if write_lock is not None:
            write_lock.release()

    elif args.func_level:

        pred_files = load_file_func(args.loc_file, ns=namespace)[: args.top_n]
        start_time = time.time()
        topn_func, func_raw_output, func_traj = fl.localize_with_p(file=pred_files, max_retry=args.max_retry, num_k=args.num_k)
        generate_time = time.time() - start_time
        if write_lock is not None:
            write_lock.acquire()
        with open(args.output_file, "a") as f:
            f.write(
                json.dumps(
                    {
                        "namespace": namespace,
                        "found_files": pred_files,
                        "found_related_locs": topn_func,
                        "func_traj": func_traj,
                        "file_traj": file_traj,
                        "function_time": generate_time
                    }
                )
                + "\n"
            )
        if write_lock is not None:
            write_lock.release()

    else:

        if len(found_files) == 0:
            return




def localize(args):

    if args.dataset == "DevEval":
        bench_data = load_jsonl("./benchmark/DevEval/data.jsonl")
        prompt_elements = load_jsonl("./benchmark/DevEval/LM_prompt_elements.jsonl")
    elif args.dataset == "CoderEval":
        bench_data = load_json("./benchmark/CoderEval/codereval.json")
        prompt_elements = load_jsonl("./benchmark/CoderEval/codereval.jsonl")
    else:
        exit(-1)

    existing_instance_ids = (
        load_existing_namespaces(args.output_file) if args.skip_existing else set()
    )

    if args.num_threads == 1:
        for bug in tqdm(bench_data, colour="MAGENTA"):
            localize_instance(
                bug, args, bench_data, prompt_elements, existing_instance_ids
            )
    else:
        with Manager() as manager:
            write_lock = manager.Lock()
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.num_threads
            ) as executor:
                futures = [
                    executor.submit(
                        localize_instance,
                        bug,
                        args,
                        bench_data,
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

    assert (
            args.file_level or args.func_level
    ), "Only one mode"





def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_folder", type=str, required=True)
    parser.add_argument("--output_file", type=str, default="loc_outputs_func.jsonl")
    parser.add_argument("--loc_file", type=str, default="loc_outputs_file.jsonl")
    parser.add_argument("--file_level", action="store_true")
    parser.add_argument("--func_level", action="store_true")
    parser.add_argument("--top_n", type=int, default=5)
    parser.add_argument("--num_k", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_retry", type=int, default=10)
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

    os.makedirs(os.path.join(args.output_folder, "localization_logs"), exist_ok=True)
    os.makedirs(args.output_folder, exist_ok=True)

    # write the arguments
    with open(f"{args.output_folder}/args.json", "w") as f:
        json.dump(vars(args), f, indent=4)


    localize(args)


if __name__ == "__main__":
    main()
