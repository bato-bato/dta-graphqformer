from src.model.llm import LLM
from src.model.pt_llm import PromptTuningLLM
from src.model.graph_llm import GraphLLM
from src.model.qformer_graph_llm import QFormerGraphLLM


load_model = {
    "llm": LLM,
    "inference_llm": LLM,
    "pt_llm": PromptTuningLLM,
    "graph_llm": GraphLLM,
    "qformer_graph_llm": QFormerGraphLLM,
}

# Replace the following with the model paths
llama_model_path = {
    "7b": "NousResearch/Llama-2-7b-hf",
    "7b_chat": "NousResearch/Llama-2-7b-chat-hf",
    "13b": "NousResearch/Llama-2-13b-hf",
    "13b_chat": "NousResearch/Llama-2-13b-chat-hf",
    "qwen3_vl_4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen2.5_vl_7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen2.5_vl_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2_vl_7b": "Qwen/Qwen2-VL-7B-Instruct",
}
