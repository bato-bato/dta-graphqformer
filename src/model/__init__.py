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

# Verified HuggingFace backbone registry (legacy G-Retriever + top 2025-2026 open-weight models)
llama_model_path = {
    # Legacy G-Retriever baselines
    "7b": "NousResearch/Llama-2-7b-hf",
    "7b_chat": "NousResearch/Llama-2-7b-chat-hf",
    "13b": "NousResearch/Llama-2-13b-hf",
    "13b_chat": "NousResearch/Llama-2-13b-chat-hf",
    # Llama-3 family
    "llama3_8b": "NousResearch/Meta-Llama-3-8B-Instruct",
    "llama3.1_8b": "meta-llama/Llama-3.1-8B-Instruct",
    # Qwen2.5 text family (rock-solid structured-to-text generation)
    "qwen2.5_3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5_7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5_14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen2.5_32b": "Qwen/Qwen2.5-32B-Instruct",
    # Qwen3 dense family (top reasoning & multilingual quality; non-thinking mode auto-configured)
    "qwen3_8b": "Qwen/Qwen3-8B",
    "qwen3_14b": "Qwen/Qwen3-14B",
    "qwen3_32b": "Qwen/Qwen3-32B",
    # Qwen-VL multimodal family
    "qwen2_vl_7b": "Qwen/Qwen2-VL-7B-Instruct",
    "qwen2.5_vl_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2.5_vl_7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen3_vl_4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen3_vl_8b": "Qwen/Qwen3-VL-8B-Instruct",
}
