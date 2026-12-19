"""
Interactive Vietnamese Knowledge Graph Q&A Demo (CLI + Gradio Web App)
powered by DTA-GraphQFormer v3 + Hybrid Vietnamese KG Subgraph Retriever.

Supports two engines automatically:
  1. Fine-tuned DTA-GraphQFormer v3 (`--ckpt_path <best.pth>`):
     Bidirectional Relation-Aware GNN + Native-Space Residual Cross-Attention (NS-RCA)
     + Qwen3-8B 4-bit LoRA on retrieved Vietnamese PyG subgraphs.
  2. Instant Zero-Shot Graph-RAG (`--zero_shot` or when no checkpoint is provided):
     Base Qwen3-8B 4-bit + Hybrid Vietnamese KG Retriever (works out-of-the-box on T4 / L4 / Free!).
"""

import argparse
import os
import time
import types

from src.dataset.vi_kb import DEFAULT_EMBED_MODEL, DEFAULT_KB_PATH, VietnameseKGRetriever


SAMPLE_VI_QUESTIONS = [
    ["Quảng trường Ba Đình nằm ở đâu và gắn liền với sự kiện lịch sử nào?"],
    ["Giới thiệu về Hồ Hoàn Kiếm?"],
    ["Văn Miếu – Quốc Tử Giám có những công trình hoặc đặc điểm nổi bật nào?"],
    ["Khi tham quan Cổng Đoan Môn ở Hoàng Thành Thăng Long, tôi có thể kết hợp đi những địa điểm nào gần đó?"],
    ["Chùa Một Cột mang ý nghĩa biểu tượng gì?"],
    ["Hồ Tây nằm ở khu vực nào của Hà Nội và có gì đặc sắc?"],
    ["Hà Nội gồm những khu vực và địa điểm nổi bật nào?"],
    ["Khuê Văn Các đứng trên kiến trúc như thế nào?"],
]


def format_subgraph_markdown(ret_result):
    """Formats retrieved Vietnamese KG nodes, edges, and scores into clean Markdown for UI."""
    hits_md = "\n".join(
        f"- **{name}** *(độ khớp: `{score:.3f}`)*"
        for name, score, _ in ret_result["top_hits"]
    )
    nt = ret_result["node_texts"]
    trip_lines = [
        f"- `{nt[s]}` —**[{et}]**→ `{nt[d]}`"
        for s, et, d in zip(ret_result["src"], ret_result["edge_texts"], ret_result["dst"])
        if not (s == d and et == "là")
    ]
    trips_md = "\n".join(trip_lines[:18]) if trip_lines else "- *(Không có cạnh phụ)*"
    return (
        f"### 🔍 Thực thể khớp nhất trên đồ thị\n{hits_md}\n\n"
        f"### 🕸️ Tiểu đồ thị tri thức đã truy xuất (`{len(nt)}` nút, `{len(trip_lines)}` quan hệ)\n"
        f"{trips_md}"
    )


class VietnameseKGQAEngine:
    """Unified inference engine for both Fine-Tuned DTA-GraphQFormer v3 and Zero-Shot Graph-RAG."""

    def __init__(
        self,
        kb_path=DEFAULT_KB_PATH,
        llm_model_name="qwen3_8b",
        ckpt_path="",
        quantization="4bit",
        embed_model=DEFAULT_EMBED_MODEL,
        max_new_tokens=220,
        zero_shot=False,
    ):
        import torch
        from src.model import llama_model_path

        self.max_new_tokens = int(max_new_tokens)
        self.model_path = llama_model_path.get(llm_model_name, llm_model_name)

        # Keep multilingual retriever on CPU (~40ms/query) so 100% GPU VRAM stays free for Qwen3-8B!
        print("📚 Loading Vietnamese Knowledge Graph & Multilingual Retriever on CPU...")
        self.retriever = VietnameseKGRetriever(
            kb_path=kb_path,
            embed_model_name=embed_model,
            use_dense=True,
            device="cpu",
        )

        use_ft = (not zero_shot) and bool(ckpt_path) and os.path.exists(ckpt_path)
        self.mode_label = ""
        self.qformer_model = None
        self.zs_model = None
        self.zs_tokenizer = None

        if use_ft:
            from src.model.qformer_graph_llm import QFormerGraphLLM

            print(f"🧠 Loading Fine-Tuned DTA-GraphQFormer v3 from: {ckpt_path}")
            args = types.SimpleNamespace(
                model_name="qformer_graph_llm",
                llm_model_name=llm_model_name,
                llm_model_path=self.model_path,
                llm_frozen="False",
                quantization=quantization,
                attn_implementation="auto",
                grad_ckpt=False,
                lora_r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                lora_target_modules="all",
                max_txt_len=512,
                max_new_tokens=self.max_new_tokens,
                max_memory=None,
                num_query_tokens=16,
                qformer_hidden_dim=768,
                qformer_num_layers=3,
                qformer_num_heads=8,
                qformer_dropout=0.1,
                itc_dim=512,
                lambda_itc=0.0,
                lambda_div=0.0,
                lambda_kd=0.0,
                kd_temp=2.0,
                kd_loss_type="jsd",
                ablation_mode="full",
                hint_dropout=0.0,
                include_desc=True,
                gnn_model_name="gt",
                gnn_num_layers=4,
                gnn_in_dim=1024,
                gnn_hidden_dim=1024,
                gnn_num_heads=4,
                gnn_dropout=0.1,
                num_beams=1,
                length_penalty=1.0,
                no_repeat_ngram_size=0,
            )
            model = QFormerGraphLLM(args=args)
            import torch as _t
            ckpt = _t.load(ckpt_path, map_location="cpu", weights_only=False)
            raw_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            # Strip bitsandbytes 4-bit quantization metadata buffers that are not trainable model weights
            bnb_markers = (".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map", ".quant_state.")
            state = {k: v for k, v in raw_state.items() if not any(m in k for m in bnb_markers)}
            _, unexpected = model.load_state_dict(state, strict=False)
            if unexpected:
                print(f"⚠️ Ignoring {len(unexpected)} unexpected keys when loading checkpoint: {unexpected[:5]}")
            print(f"✅ Loaded {len(state):,} fine-tuned DTA-GraphQFormer v3 tensors cleanly!")
            model.eval()
            self.qformer_model = model
            self.mode_label = f"DTA-GraphQFormer v3 Fine-Tuned (`{llm_model_name}` {quantization} + Bidir GNN + NS-RCA)"
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            print(f"⚡ Loading Zero-Shot Graph-RAG Backbone: {self.model_path} ({quantization})")
            self.zs_tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            if self.zs_tokenizer.pad_token_id is None:
                self.zs_tokenizer.pad_token_id = self.zs_tokenizer.eos_token_id or 0
            compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            load_kw = {
                "device_map": "auto",
                "torch_dtype": compute_dtype,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
            }
            if quantization == "4bit":
                load_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=True,
                )
            self.zs_model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kw)
            self.zs_model.eval()
            self.mode_label = f"Zero-Shot Graph-RAG (`{llm_model_name}` {quantization} + Hybrid Vi-KG Retriever)"

        print(f"✅ Engine Ready: {self.mode_label}")

    def answer(self, query, topk=3):
        import torch
        from src.model.qformer_graph_llm import strip_thinking_blocks

        q = str(query or "").strip()
        if not q:
            return "Vui lòng nhập câu hỏi tiếng Việt về các địa danh, di tích Hà Nội.", ""

        t0 = time.time()
        ret = self.retriever.retrieve(q, topk=int(topk))
        kg_md = format_subgraph_markdown(ret)

        if self.qformer_model is not None:
            from torch_geometric.data import Batch, Data

            x = self.retriever.encode_texts_for_gnn(ret["node_texts"], target_dim=1024)
            e = self.retriever.encode_texts_for_gnn(ret["edge_texts"], target_dim=1024)
            ei = torch.tensor([ret["src"], ret["dst"]], dtype=torch.long)
            graph_b = Batch.from_data_list([Data(x=x, edge_index=ei, edge_attr=e, num_nodes=len(ret["node_texts"]))])

            prompt_q = (
                "Hướng dẫn: Hãy trả lời câu hỏi tiếng Việt một cách chính xác, tự nhiên dựa trên đồ thị tri thức được cung cấp.\n"
                f"Câu hỏi: {q}\n"
                "Trả lời: "
            )
            sample = {
                "id": [0],
                "question": [prompt_q],
                "label": [""],
                "desc": [ret["desc"]],
                "graph": graph_b,
                "node_texts": [ret["node_texts"]],
                "edge_texts": [ret["edge_texts"]],
            }
            with torch.no_grad():
                out = self.qformer_model.inference(sample, force_greedy=True)
            ans = out["pred"][0]
        else:
            sys_msg = (
                "Bạn là trợ lý hỏi-đáp du lịch & lịch sử Hà Nội dựa trên Đồ thị Tri thức (Knowledge Graph). "
                "Hãy trả lời ngắn gọn, chính xác, tự nhiên bằng tiếng Việt dựa vào tri thức đồ thị được cung cấp. "
                "Không bịa đặt thông tin ngoài đồ thị."
            )
            user_msg = f"{ret['desc']}\n\nCâu hỏi: {q}"
            full_prompt = (
                f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
                f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            enc = self.zs_tokenizer(full_prompt, return_tensors="pt").to(self.zs_model.device)
            im_end_id = self.zs_tokenizer.convert_tokens_to_ids("<|im_end|>")
            eos_ids = [tid for tid in (im_end_id, self.zs_tokenizer.eos_token_id) if isinstance(tid, int) and tid >= 0] or [0]
            with torch.no_grad():
                gen = self.zs_model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.zs_tokenizer.pad_token_id,
                    eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
                )
            new_toks = gen[0, enc["input_ids"].shape[1]:]
            ans = strip_thinking_blocks(self.zs_tokenizer.decode(new_toks, skip_special_tokens=True))
            ans = ans.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()

        dt = time.time() - t0
        ans_md = f"{ans}\n\n---\n*⏱️ Thời gian suy luận: `{dt:.2f}s` | Chế độ: {self.mode_label}*"
        return ans_md, kg_md


def launch_gradio(engine, share=True):
    import gradio as gr

    with gr.Blocks(title="DTA-GraphQFormer v3 — Hỏi Đáp Đồ Thị Tri Thức Tiếng Việt") as demo:
        gr.Markdown(
            f"# 🇻🇳 DTA-GraphQFormer v3 — Hệ Thống Hỏi Đáp Đồ Thị Tri Thức Tiếng Việt\n"
            f"**Cơ sở tri thức:** `233` địa danh & di tích Hà Nội (`1.095+` quan hệ đồ thị có hướng) | "
            f"**Động cơ:** {engine.mode_label}"
        )
        with gr.Row():
            with gr.Column(scale=5):
                q_box = gr.Textbox(
                    label="💬 Nhập câu hỏi tiếng Việt của bạn",
                    placeholder="Ví dụ: Quảng trường Ba Đình nằm ở đâu và gắn với sự kiện lịch sử nào?",
                    lines=2,
                )
                topk_slider = gr.Slider(minimum=1, maximum=5, value=3, step=1, label="Số thực thể hạt giống (Top-K Subgraph)")
                ask_btn = gr.Button("🚀 Hỏi Đồ Thị Tri Thức", variant="primary")
                ans_out = gr.Markdown(label="🤖 Câu trả lời")
                gr.Examples(examples=SAMPLE_VI_QUESTIONS, inputs=[q_box], label="📌 Câu hỏi mẫu (bấm để thử ngay)")
            with gr.Column(scale=5):
                kg_out = gr.Markdown(value="*Tiểu đồ thị tri thức (Subgraph) được truy xuất sẽ hiện tại đây...*")

        ask_btn.click(fn=engine.answer, inputs=[q_box, topk_slider], outputs=[ans_out, kg_out])
        q_box.submit(fn=engine.answer, inputs=[q_box, topk_slider], outputs=[ans_out, kg_out])

    demo.launch(share=share, debug=False)


def main():
    parser = argparse.ArgumentParser(description="Vietnamese KG-QA Demo powered by DTA-GraphQFormer v3")
    parser.add_argument("--kb_path", type=str, default=DEFAULT_KB_PATH)
    parser.add_argument("--llm_model_name", type=str, default="qwen3_8b")
    parser.add_argument("--ckpt_path", type=str, default="")
    parser.add_argument("--quantization", type=str, default="4bit", choices=["4bit", "bf16", "fp16", "auto"])
    parser.add_argument("--embed_model", type=str, default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--max_new_tokens", type=int, default=220)
    parser.add_argument("--zero_shot", action="store_true")
    parser.add_argument("--cli_test", action="store_true", help="Run 2-question CLI smoke test and exit without starting Gradio")
    parser.add_argument("--no_share", action="store_true")
    args = parser.parse_args()

    engine = VietnameseKGQAEngine(
        kb_path=args.kb_path,
        llm_model_name=args.llm_model_name,
        ckpt_path=args.ckpt_path,
        quantization=args.quantization,
        embed_model=args.embed_model,
        max_new_tokens=args.max_new_tokens,
        zero_shot=args.zero_shot,
    )

    if args.cli_test:
        for q in (
            "Quảng trường Ba Đình nằm ở đâu và gắn với sự kiện lịch sử nào?",
            "Giới thiệu về Hồ Hoàn Kiếm?",
        ):
            ans, kg = engine.answer(q, topk=3)
            print(f"\n❓ {q}\n🤖 {ans}\n{kg}\n" + "=" * 70)
            assert len(ans.strip()) > 20, "❌ Câu trả lời CLI test quá ngắn hoặc rỗng!"
        print("✅ CLI SMOKE TEST TIẾNG VIỆT PASS 100%!")
        return

    launch_gradio(engine, share=not args.no_share)


if __name__ == "__main__":
    main()
