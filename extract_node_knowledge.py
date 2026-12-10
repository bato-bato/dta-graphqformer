import os
import sys
import json
import argparse
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable
    tqdm.write = print

from src.utils.kb_llm import (
    MODEL_MAP,
    sanitize_filename,
    load_llm_and_tokenizer,
    generate_chat_response,
)


def build_node_context(node):
    """Constructs comprehensive context for LLM prompt."""
    node_name = node.get("name", "")
    node_name_vi = node.get("name_vi", "")
    description = node.get("description", "")
    description_vi = node.get("description_vi", "")
    visual_cues = node.get("visual_cues", "")
    description_graph = node.get("description_graph", "")
    node_type = node.get("type", "")

    doc_snippets = []
    for doc in node.get("documents", []):
        title = doc.get("title", "")
        content = doc.get("content", "")[:350]
        if title or content:
            doc_snippets.append(f"  - Document: '{title}'\n    Snippet: {content}")

    docs_text = "\n".join(doc_snippets) if doc_snippets else "  No extra document attached."

    return f"""Node ID: {node.get('kb_id', '')}
Name (English): {node_name}
Name (Vietnamese): {node_name_vi}
Type: {node_type}
English Description: {description}
Vietnamese Description: {description_vi}
Visual Cues / Characteristics: {visual_cues}
Graph Relations / Features: {description_graph}
Attached Knowledge Documents:
{docs_text}"""


def generate_node_knowledge(model, tokenizer, context, max_new_tokens=512):
    """Generates structured English knowledge text for a node using LLM."""
    system_prompt = (
        "You are an expert Knowledge Graph Architect and Domain Expert in Tourism and Cultural Heritage."
    )

    user_prompt = f"""Based on the node context provided below and your comprehensive intrinsic world knowledge, write a fact-dense, highly structured narrative prose text describing the entity.

[NODE CONTEXT]
{context}

[PROMPT REQUIREMENTS FOR KNOWLEDGE GRAPH EXTRACTION]
1. FORMAT & STYLE: Write strictly in continuous, fluent ENGLISH NARRATIVE PROSE (văn xuôi). Do NOT use bullet points, list items, or raw triplet notation.
2. FACT DENSITY: Ensure every sentence expresses clear, explicit Subject-Predicate-Object relationships (geography, history, architecture, culture, and surrounding landmarks).
3. ENTITY CLARITY: Always use full, explicit entity names instead of vague pronouns (e.g., use "Ba Dinh Square" instead of "it" or "this place").
4. CONTENT COVERAGE:
   - Geographic location and administrative context.
   - Historical origin, dates, and historical figures.
   - Architectural style, construction materials, and visual features.
   - Cultural significance, symbolic value, and tourism activities.
5. FLUENCY: The text must read as high-quality encyclopedic narrative prose while maintaining maximum precision for downstream graph triplet extraction.

[FACT-DENSE ENGLISH PROSE OUTPUT]:"""

    return generate_chat_response(
        model,
        tokenizer,
        system_prompt,
        user_prompt,
        max_new_tokens=max_new_tokens,
        min_new_tokens=30,
    )


def main():
    parser = argparse.ArgumentParser(description="Extract English Node Knowledge using LLM with Resume Support.")
    parser.add_argument("--json_input", type=str, default="kb_full_export_2026-08-23.json", help="Input KB export JSON file")
    parser.add_argument("--llm_model", type=str, default="qwen2.5_14b", choices=list(MODEL_MAP.keys()), help="LLM model key to use")
    parser.add_argument("--custom_model_path", type=str, default="", help="Custom HuggingFace model path override")
    parser.add_argument("--output_dir", type=str, default="extracted_knowledge", help="Base output directory")
    parser.add_argument("--load_in_4bit", action="store_true", help="Load model in 4-bit quantization")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Max new tokens per node generation")
    args = parser.parse_args()

    model_path = args.custom_model_path if args.custom_model_path else MODEL_MAP[args.llm_model]
    model_key = args.llm_model if not args.custom_model_path else sanitize_filename(args.custom_model_path.split('/')[-1])

    model_output_dir = os.path.join(args.output_dir, model_key)
    os.makedirs(model_output_dir, exist_ok=True)
    consolidated_json_path = os.path.join(args.output_dir, f"{model_key}_knowledge_all_nodes.json")

    if not os.path.exists(args.json_input):
        print(f"❌ Error: Input JSON file '{args.json_input}' not found!")
        sys.exit(1)

    print(f"📄 Loading KB dataset from '{args.json_input}'...")
    with open(args.json_input, "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    nodes = kb_data.get("nodes_flat", [])
    total_nodes = len(nodes)
    print(f"📊 Found {total_nodes} nodes in total.")

    model, tokenizer = load_llm_and_tokenizer(model_key, model_path, load_in_4bit=args.load_in_4bit)

    all_nodes_knowledge = []
    skipped_count = 0
    generated_count = 0

    print(f"\n🧠 Starting knowledge extraction for {total_nodes} nodes...")
    for idx, node in enumerate(tqdm(nodes, desc=f"Processing [{model_key}]")):
        kb_id = node.get("kb_id") or node.get("id") or f"node_{idx}"
        safe_kb_id = sanitize_filename(kb_id)
        txt_filepath = os.path.join(model_output_dir, f"{safe_kb_id}.txt")

        if os.path.exists(txt_filepath) and os.path.getsize(txt_filepath) > 20:
            with open(txt_filepath, "r", encoding="utf-8") as f_exist:
                kn_text = f_exist.read().strip()
            skipped_count += 1
        else:
            context = build_node_context(node)
            kn_text = generate_node_knowledge(model, tokenizer, context, max_new_tokens=args.max_new_tokens)
            with open(txt_filepath, "w", encoding="utf-8") as f_out:
                f_out.write(kn_text)
            generated_count += 1

        all_nodes_knowledge.append({
            "index": idx,
            "id": node.get("id"),
            "kb_id": kb_id,
            "name": node.get("name"),
            "name_vi": node.get("name_vi"),
            "type": node.get("type"),
            "parent_id": node.get("parent_id"),
            "llm_model": model_key,
            "llm_knowledge_en": kn_text,
        })

    print(f"\n💾 Saving consolidated JSON to '{consolidated_json_path}'...")
    with open(consolidated_json_path, "w", encoding="utf-8") as f_json:
        json.dump({
            "export_info": kb_data.get("export_info", {}),
            "llm_model": model_key,
            "llm_model_path": model_path,
            "total_nodes": len(all_nodes_knowledge),
            "nodes_knowledge": all_nodes_knowledge,
        }, f_json, ensure_ascii=False, indent=2)

    print("\n✅ ==================== EXTRACTION COMPLETED ====================")
    print(f"✅ LLM Model           : {model_key}")
    print(f"📁 Node TXT Folder     : {model_output_dir}")
    print(f"📄 Consolidated JSON   : {consolidated_json_path}")
    print(f"⏩ Skipped (Resumed)   : {skipped_count} nodes")
    print(f"✨ Newly Generated     : {generated_count} nodes")
    print("=================================================================\n")


if __name__ == "__main__":
    main()
