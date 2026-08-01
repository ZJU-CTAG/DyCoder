import argparse
import json

def calculate_average_times(file_path):
    index_times = []
    retrieve_times = []
    generate_times = []

    with open(file_path, "r") as f:
        for line in f:
            data = json.loads(line)
            if "index_time" in data and "retrieve_time" in data and "generate_time" in data:
                index_times.append(data["index_time"])
                retrieve_times.append(data["retrieve_time"])
                generate_times.append(data["generate_time"])

    avg_index_time = sum(index_times) / len(index_times) if index_times else 0
    avg_retrieve_time = sum(retrieve_times) / len(retrieve_times) if retrieve_times else 0
    avg_generate_time = sum(generate_times) / len(generate_times) if generate_times else 0

    return avg_index_time, avg_retrieve_time, avg_generate_time

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_file", type=str, default="results_trajs.jsonl")
    args = parser.parse_args()
    result_file = args.result_file
    avg_index, avg_retrieve, avg_generate = calculate_average_times(result_file)
    print(f"Index: {avg_index:.2f} s")
    print(f"Retrieve: {avg_retrieve:.2f} s")
    print(f"Generation: {avg_generate:.2f} s")