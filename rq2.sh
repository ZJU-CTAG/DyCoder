export PYTHONPATH=$PYTHONPATH:$(pwd)
export PROJECT_FILE_LOC="./repo_structures_CoderEval"
export INDEX_PREFIX="./embedding_codereval"
export HF_ENDPOINT=https://hf-mirror.com

export EMED_KEY=""
export EMED_BASE=""

export OPENAI_API_KEY=""
export OPENAI_BASE_URL=""


models=("gpt-4o-mini")
model_names=("gpt-4o-mini")

backend=("openai")
threads=230
dataset="CoderEval"


for i in "${!models[@]}"; do
 python src/generate.py \
   --output_folder "results/${models[$i]}/${dataset}" \
   --loc_file "results/${models[$i]}/${dataset}/loc_func.jsonl" \
   --output_file "result_wo_dygraph.jsonl" \
   --temperature 0.8 \
   --top_n 10 \
   --model "${model_names[$i]}" \
   --backend "${backend[$i]}" \
   --dataset "${dataset}" \
   --skip_existing \
   --num_threads ${threads} \
   --num_samples 5 \
   --use_embedding \
   --embed_model_name "qwen3_embedding"
done

for i in "${!models[@]}"; do
 python src/generate.py \
   --output_folder "results/${models[$i]}/${dataset}" \
   --loc_file "results/${models[$i]}/${dataset}/loc_func.jsonl" \
   --output_file "result_wo_semantic.jsonl" \
   --temperature 0.8 \
   --top_n 10 \
   --model "${model_names[$i]}" \
   --backend "${backend[$i]}" \
   --dataset "${dataset}" \
   --skip_existing \
   --num_threads ${threads} \
   --num_samples 5 \
   --use_embedding \
   --no_llm \
   --embed_model_name "qwen3_embedding"
done

for i in "${!models[@]}"; do
 python src/generate.py \
   --output_folder "results/${models[$i]}/${dataset}" \
   --loc_file "results/${models[$i]}/${dataset}/loc_func.jsonl" \
   --output_file "result_wo_similarity.jsonl" \
   --temperature 0.8 \
   --top_n 10 \
   --model "${model_names[$i]}" \
   --backend "${backend[$i]}" \
   --dataset "${dataset}" \
   --skip_existing \
   --num_threads ${threads} \
   --num_samples 5
done





