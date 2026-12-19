import ast
import base64
import json
import math
import os
import py_compile
import tempfile
import types
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestStaticSyntaxAndSecurity(unittest.TestCase):
    """Verifies syntax validity and critical static regression guards across all Python files."""

    def _all_python_files(self):
        py_files = []
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "__MACOSX", ".ipynb_checkpoints"}]
            for f in files:
                if f.endswith(".py"):
                    py_files.append(os.path.join(root, f))
        return py_files

    def test_all_python_files_compile_cleanly(self):
        py_files = self._all_python_files()
        self.assertGreaterEqual(len(py_files), 20)
        for path in py_files:
            py_compile.compile(path, doraise=True)

    def test_no_hardcoded_serpapi_secret_or_personal_email(self):
        for path in self._all_python_files():
            if os.path.abspath(path) == os.path.abspath(__file__):
                continue
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertNotIn("05697be49c6666b67d24c648df535ba20098665e0ee4115d68998862dde5b5be", src, f"Exposed API key in {path}")
            self.assertNotIn("quyndhuce@gmail.com", src, f"Hardcoded personal email in {path}")

    def test_gnn_uses_layernorm_not_batchnorm1d(self):
        gnn_path = os.path.join(REPO_ROOT, "src", "model", "gnn.py")
        with open(gnn_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        used = attrs | names
        self.assertNotIn("BatchNorm1d", used)
        self.assertIn("LayerNorm", used)

    def test_train_has_no_val_loss_threshold_hack_or_test_peek(self):
        train_path = os.path.join(REPO_ROOT, "train.py")
        with open(train_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("loss.item() > 25.0", src)
        self.assertIn("mean_val_loss < best_val_loss", src)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            # Ensure best_val_loss is never compared against raw unaveraged `val_loss`
            if isinstance(node, ast.Compare):
                if isinstance(node.left, ast.Name) and node.left.id == "val_loss":
                    self.fail("train.py must compare mean_val_loss, never summed val_loss!")
            # Ensure test_dataset is NEVER referenced in code inside the training epoch loop
            if isinstance(node, ast.For):
                seg = ast.get_source_segment(src, node) or ""
                if "for step, batch in enumerate(train_loader):" in seg:
                    used_names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                    self.assertNotIn("test_dataset", used_names)

    def test_v3_architectural_and_micro_bug_guards(self):
        def _read(rel_path):
            with open(os.path.join(REPO_ROOT, rel_path), "r", encoding="utf-8") as fh:
                return fh.read()

        # 1. seed.py must not set cudnn.benchmark = True alongside deterministic = True
        seed_src = _read(os.path.join("src", "utils", "seed.py"))
        self.assertIn("cudnn.benchmark = False", seed_src)
        self.assertIn("manual_seed_all", seed_src)

        # 2. qformer_graph_llm.py must keep eval() val_loss pure CLM, pass position_ids, and include Bidir + NS-RCA
        qf_src = _read(os.path.join("src", "model", "qformer_graph_llm.py"))
        self.assertIn("if self.training and q_latent is not None:", qf_src)
        self.assertIn('"position_ids": self._build_position_ids(attention_mask)', qf_src)
        self.assertIn("reverse_edge_emb", qf_src)
        self.assertIn("native_res_scale", qf_src)
        self.assertNotIn("p_clean.strip('\"\\'')", qf_src)

        # 3. graph_llm.py must also pass position_ids for train/eval RoPE alignment
        gl_src = _read(os.path.join("src", "model", "graph_llm.py"))
        self.assertIn("position_ids=position_ids", gl_src)

        # 4. ckpt.py fallback glob must include hint_tag, desc_tag, and run_tag
        ckpt_src = _read(os.path.join("src", "utils", "ckpt.py"))
        self.assertIn("{kd_tag}{ablation_tag}{hint_tag}{desc_tag}{run_tag}", ckpt_src)

        # 5. train.py must never disable gradient checkpointing via model.model.eval()
        tr_src = _read("train.py")
        self.assertIn("is_gradient_checkpointing", tr_src)

    def test_webnlg_preprocess_clones_y_emb_storage(self):
        p = os.path.join(REPO_ROOT, "src", "dataset", "preprocess", "web_nlg.py")
        with open(p, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn(".unsqueeze(0).clone()", src)
        self.assertIn("normalize_kg_text", src)
        self.assertIn("local_raw_path", src)
        self.assertIn("hf_hub_download", src)
        self.assertIn("packed_webnlg.pt", src)

    def test_lm_modeling_has_no_top_level_gensim_import(self):
        p = os.path.join(REPO_ROOT, "src", "utils", "lm_modeling.py")
        with open(p, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        top_level_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_imports.add(node.module.split(".")[0])
        self.assertNotIn("gensim", top_level_imports, "gensim must be lazy-imported inside load_word2vec()")

    def test_notebooks_have_zero_shell_bang_commands(self):
        import glob, re
        nb_files = sorted(glob.glob(os.path.join(REPO_ROOT, "notebooks", "*.ipynb")))
        self.assertGreaterEqual(len(nb_files), 3)
        for nb_path in nb_files:
            with open(nb_path, "r", encoding="utf-8") as f:
                nb = json.load(f)
            for ci, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                for ln in "".join(cell["source"]).splitlines():
                    self.assertFalse(
                        bool(re.match(r"^\s*!", ln)),
                        f"Found silent '!' shell command in {os.path.basename(nb_path)} cell {ci}: {ln}",
                    )
                cleaned = "\n".join(
                    (re.match(r"^(\s*)", ln).group(1) + "pass" if re.match(r"^\s*[!%]", ln) else ln)
                    for ln in "".join(cell["source"]).splitlines()
                )
                tree = ast.parse(cleaned, filename=f"{os.path.basename(nb_path)}:cell_{ci}")
                defined = set(dir(__builtins__ if isinstance(__builtins__, dict) else __builtins__))
                if isinstance(__builtins__, dict):
                    defined = set(__builtins__.keys())
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        for a in node.names:
                            defined.add(a.asname or a.name.split(".")[0])
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        defined.add(node.name)
                        if hasattr(node, "args"):
                            for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                                defined.add(a.arg)
                            if node.args.vararg:
                                defined.add(node.args.vararg.arg)
                            if node.args.kwarg:
                                defined.add(node.args.kwarg.arg)
                    elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                        defined.add(node.id)
                    elif isinstance(node, ast.ExceptHandler) and node.name:
                        defined.add(node.name)
                undef = sorted({
                    n.id for n in ast.walk(tree)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined
                })
                self.assertEqual(undef, [], f"Undefined names in {os.path.basename(nb_path)} cell {ci}: {undef}")

    def test_no_hardcoded_no_repeat_ngram_size_3(self):
        for rel in ("extract_teacher_logits.py", os.path.join("src", "model", "qformer_graph_llm.py")):
            with open(os.path.join(REPO_ROOT, rel), "r", encoding="utf-8") as f:
                src = f.read()
            self.assertNotIn('["no_repeat_ngram_size"] = 3', src, f"Hardcoded no_repeat_ngram_size=3 found in {rel}")

    def test_extract_web_imports_base64_and_html(self):
        web_path = os.path.join(REPO_ROOT, "extract_web_knowledge.py")
        with open(web_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
        self.assertIn("base64", imported)
        self.assertIn("html", imported)


class TestLRSchedule(unittest.TestCase):
    def test_config_cli_defaults_and_ablation_flags(self):
        import sys
        from unittest.mock import patch
        from src.config import parse_args_llama

        with patch.object(sys, "argv", ["train.py", "--dataset", "web_nlg", "--model_name", "qformer_graph_llm", "--ablation_mode", "no_role_emb", "--no_entity_hint"]):
            args = parse_args_llama()
        self.assertEqual(args.dataset, "web_nlg")
        self.assertEqual(args.model_name, "qformer_graph_llm")
        self.assertEqual(args.ablation_mode, "no_role_emb")
        self.assertTrue(args.no_entity_hint)
        self.assertEqual(args.qformer_hidden_dim, 768)
        self.assertEqual(args.qformer_num_layers, 3)
        self.assertEqual(args.itc_dim, 512)
        self.assertEqual(args.quantization, "auto")
        self.assertEqual(args.attn_implementation, "auto")
        self.assertEqual(args.lora_r, 16)
        self.assertEqual(args.lora_alpha, 32)
        self.assertEqual(args.lora_target_modules, "all")
        self.assertIsNone(args.max_memory)
        self.assertEqual(args.lambda_kd, 0.5)
        self.assertEqual(args.kd_temp, 2.0)
        self.assertEqual(args.kd_loss_type, "jsd")

        with patch.object(sys, "argv", ["train.py", "--ablation_mode", "no_kd", "--teacher_cache", "cache.pt", "--kd_loss_type", "reverse_kl", "--include_desc", "--preview_every", "0"]):
            args_kd = parse_args_llama()
        self.assertEqual(args_kd.ablation_mode, "no_kd")
        self.assertEqual(args_kd.teacher_cache, "cache.pt")
        self.assertEqual(args_kd.kd_loss_type, "reverse_kl")
        self.assertTrue(args_kd.include_desc)
        self.assertEqual(args_kd.preview_every, 0)
        self.assertEqual(args_kd.no_repeat_ngram_size, 0)
        self.assertEqual(args_kd.max_train_samples, 0)
        self.assertEqual(args_kd.max_val_samples, 0)
        self.assertEqual(args_kd.max_test_samples, 0)

        with patch.object(sys, "argv", [
            "train.py", "--max_train_samples", "16", "--max_val_samples", "8", "--max_test_samples", "4",
            "--graph_lr", "1.5e-4", "--lora_warmup_ratio", "0.25", "--hint_dropout", "0.3",
            "--run_tag", "v3", "--ablation_mode", "no_native_res",
        ]):
            args_sm = parse_args_llama()
        self.assertEqual((args_sm.max_train_samples, args_sm.max_val_samples, args_sm.max_test_samples), (16, 8, 4))
        self.assertAlmostEqual(args_sm.graph_lr, 1.5e-4)
        self.assertAlmostEqual(args_sm.lora_warmup_ratio, 0.25)
        self.assertAlmostEqual(args_sm.hint_dropout, 0.3)
        self.assertEqual(args_sm.run_tag, "v3")
        self.assertEqual(args_sm.ablation_mode, "no_native_res")

    def test_kb_llm_strong_models_and_qwen3_think_stripping(self):
        from src.utils.kb_llm import MODEL_MAP, strip_thinking_blocks

        for key in ("qwen2.5_32b", "qwen3_32b", "qwen3_14b", "qwen3_8b", "llama3.1_8b"):
            self.assertIn(key, MODEL_MAP)

        raw = "<think>\nLet me analyze the graph carefully.\n</think>\nBa Dinh Square is located in Hanoi, Vietnam."
        self.assertEqual(strip_thinking_blocks(raw), "Ba Dinh Square is located in Hanoi, Vietnam.")
        unclosed = "Hanoi is the capital.<think>unfinished reasoning"
        self.assertEqual(strip_thinking_blocks(unclosed), "Hanoi is the capital.")

    def test_warmup_and_cosine_decay_including_low_lr(self):
        from src.utils.lr_schedule import adjust_learning_rate

        # Standard LR = 1e-4
        args = types.SimpleNamespace(warmup_epochs=1.0, num_epochs=5.0)
        pg = {"lr": 0.0}
        lr0 = adjust_learning_rate(pg, 1e-4, 0.0, args)
        lr_mid = adjust_learning_rate(pg, 1e-4, 0.5, args)
        lr_peak = adjust_learning_rate(pg, 1e-4, 1.0, args)
        lr_end = adjust_learning_rate(pg, 1e-4, 5.0, args)
        self.assertGreater(lr0, 0.0)
        self.assertAlmostEqual(lr_mid, 5e-5, places=9)
        self.assertAlmostEqual(lr_peak, 1e-4, places=9)
        self.assertAlmostEqual(lr_end, 5e-6, places=9)

        # Low LR = 1e-6 (< 5e-6) must decay DOWN, never UP!
        lr_low_peak = adjust_learning_rate(pg, 1e-6, 1.0, args)
        lr_low_end = adjust_learning_rate(pg, 1e-6, 5.0, args)
        self.assertAlmostEqual(lr_low_peak, 1e-6, places=11)
        self.assertLess(lr_low_end, lr_low_peak)
        self.assertAlmostEqual(lr_low_end, 1e-7, places=11)

        # Edge case: num_epochs == warmup_epochs must not divide by zero
        args_eq = types.SimpleNamespace(warmup_epochs=2.0, num_epochs=2.0)
        lr_eq = adjust_learning_rate(pg, 1e-4, 2.0, args_eq)
        self.assertTrue(math.isfinite(lr_eq))

        # Differential LR + Progressive LoRA Warm-Start schedule
        from src.utils.lr_schedule import adjust_optimizer_lrs
        args_v3 = types.SimpleNamespace(lr=2e-5, warmup_epochs=0.2, num_epochs=2.0)
        fake_opt = types.SimpleNamespace(param_groups=[
            {"lr": 0.0, "base_lr": 1.5e-4, "start_epoch": 0.0},
            {"lr": 0.0, "base_lr": 2e-5, "start_epoch": 0.5},
        ])
        lrs_early = adjust_optimizer_lrs(fake_opt, 0.25, args_v3)
        self.assertGreater(lrs_early[0], 1e-4)
        self.assertEqual(lrs_early[1], 0.0)  # LoRA held at 0 during warm-start!
        lrs_mid = adjust_optimizer_lrs(fake_opt, 0.70, args_v3)
        self.assertAlmostEqual(lrs_mid[1], 2e-5, places=8)
        lrs_end = adjust_optimizer_lrs(fake_opt, 2.0, args_v3)
        self.assertLess(lrs_end[1], 2e-5)
        self.assertGreater(lrs_end[1], 0.0)


class TestWebNLGEvaluationMetrics(unittest.TestCase):
    def test_corpus_bleu_rouge_chrf_exact_and_multiref(self):
        from src.utils.evaluate import (
            compute_corpus_bleu4,
            compute_multi_ref_rouge_l,
            compute_multi_ref_chrf,
            compute_webnlg_metrics_from_pairs,
            get_accuracy_web_nlg,
        )

        # Exact match yields 100.0 across all metrics
        hyps = ["Aarhus Airport serves the city of Aarhus, Denmark."]
        refs = [["Aarhus Airport serves the city of Aarhus, Denmark."]]
        self.assertAlmostEqual(compute_corpus_bleu4(hyps, refs), 100.0, places=4)
        self.assertAlmostEqual(compute_multi_ref_rouge_l(hyps, refs), 100.0, places=4)
        self.assertAlmostEqual(compute_multi_ref_chrf(hyps, refs), 100.0, places=4)

        # Multi-ref scores higher when hypothesis matches 2nd reference
        hyp2 = ["The airport of Aarhus, Denmark is Aarhus Airport."]
        single_ref = [["Aarhus Airport serves the city of Aarhus, Denmark."]]
        multi_ref = [[
            "Aarhus Airport serves the city of Aarhus, Denmark.",
            "The airport of Aarhus, Denmark is Aarhus Airport.",
        ]]
        bleu_single = compute_corpus_bleu4(hyp2, single_ref)
        bleu_multi = compute_corpus_bleu4(hyp2, multi_ref)
        self.assertAlmostEqual(bleu_multi, 100.0, places=4)
        self.assertGreater(bleu_multi, bleu_single)

        # Empty hypothesis returns 0.0 safely
        self.assertEqual(compute_corpus_bleu4([""], refs), 0.0)
        self.assertEqual(compute_multi_ref_rouge_l([""], refs), 0.0)
        self.assertEqual(compute_multi_ref_chrf([""], refs), 0.0)

        # End-to-end JSONL evaluation
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = os.path.join(tmpdir, "raw.json")
            pred_path = os.path.join(tmpdir, "pred.csv")
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump([
                    {"targets": ["Ref one text here.", "The cat sat on the warm mat."]},
                    {"all_targets": "Another sentence.|Hanoi is the capital of Vietnam."},
                ], f)
            with open(pred_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": 0, "pred": "The cat sat on the warm mat.", "label": "Ref one text here."}) + "\n")
                f.write(json.dumps({"id": 1, "pred": "Hanoi is the capital of Vietnam.", "label": "Another sentence."}) + "\n")

            score = get_accuracy_web_nlg(pred_path, raw_data_path=raw_path)
            self.assertAlmostEqual(score, 100.0, places=3)

            m = compute_webnlg_metrics_from_pairs(
                ["The cat sat on the warm mat.", "Hanoi is the capital of Vietnam."],
                [["Ref one text here.", "The cat sat on the warm mat."], ["Another sentence.", "Hanoi is the capital of Vietnam."]],
            )
            self.assertEqual(m["avg_refs_per_sample"], 2.0)
            self.assertAlmostEqual(m["rouge_l"], 100.0, places=3)

    def test_vietnamese_kb_graph_qa_and_eval(self):
        import importlib.util
        from src.utils.evaluate import get_accuracy_vi_kb_qa

        vi_kb_path = os.path.join(REPO_ROOT, "src", "dataset", "vi_kb.py")
        spec = importlib.util.spec_from_file_location("vi_kb_local", vi_kb_path)
        vi_kb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vi_kb)

        kb_json = os.path.join(REPO_ROOT, "kb_full_export_2026-08-23.json")
        self.assertTrue(os.path.exists(kb_json))
        kb = vi_kb.load_vietnamese_kb_graph(kb_json)
        self.assertGreaterEqual(len(kb["nodes_by_id"]), 230)
        self.assertGreaterEqual(len(kb["all_triplets"]), 1000)

        samples = vi_kb.generate_vi_kb_qa_pairs(kb, seed=42)
        self.assertGreaterEqual(len(samples), 1400)
        for s in samples:
            self.assertGreaterEqual(len(s["node_texts"]), 1)
            self.assertGreaterEqual(len(s["edge_texts"]), 1)
            self.assertLessEqual(len(s["node_texts"]), 18)
            self.assertLessEqual(len(s["edge_texts"]), 22)

        ret = vi_kb.VietnameseKGRetriever(kb_path=kb_json, use_dense=False)
        hit = ret.retrieve("Ho Hoan Kiem nam o dau?", topk=3)
        self.assertEqual(hit["top_hits"][0][0], "Hồ Hoàn Kiếm")

        with tempfile.TemporaryDirectory() as tmpdir:
            vp = os.path.join(tmpdir, "vi_pred.csv")
            with open(vp, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": 0, "pred": "Hồ Tây nằm tại quận Tây Hồ, Hà Nội.", "label": "Hồ Tây nằm tại quận Tây Hồ, Hà Nội."}, ensure_ascii=False) + "\n")
            score = get_accuracy_vi_kb_qa(vp)
            self.assertAlmostEqual(score, 100.0, places=3)


class TestKnowledgeExtractionFixes(unittest.TestCase):
    def test_bing_base64_decoding_and_html_extraction(self):
        import extract_web_knowledge as ewk

        original_url = "https://dulichvietnam.com.vn/ha-noi/ho-hoan-kiem"
        encoded = base64.urlsafe_b64encode(original_url.encode("utf-8")).decode("ascii").rstrip("=")
        self.assertEqual(ewk.decode_bing_u_param(encoded), original_url)

        sample_html = """
        <html><head><script>var secret = 1;</script><style>.a{}</style></head>
        <body>
          <nav><p>Menu item that is very long and should be completely ignored by navigation filter.</p></nav>
          <p>Hoan Kiem Lake &amp; Ngoc Son Temple are iconic historic landmarks in the heart of Hanoi, Vietnam, visited by millions of travelers every year.</p>
          <p>Visitors can admire the red Huc Bridge&nbsp;and explore traditional culture around the Old Quarter throughout all four seasons.</p>
          <p>Copyright 2026 All rights reserved cookie policy.</p>
        </body></html>
        """
        text = ewk.extract_clean_text_from_html(sample_html)
        self.assertIsNotNone(text)
        self.assertIn("Hoan Kiem Lake & Ngoc Son Temple", text)
        self.assertNotIn("&amp;", text)
        self.assertNotIn("Copyright", text)
        self.assertNotIn("var secret", text)

    def test_wiki_resume_header_parsing_and_false_positive_guard(self):
        import extract_wiki_knowledge as ewki

        saved = (
            "Source URL: https://en.wikipedia.org/wiki/Ba_Dinh_Square\n"
            "Article Title: Ba Dinh Square\n\n"
            "Ba Dinh Square is a historic public square in Hanoi, Vietnam."
        )
        url, title, prose = ewki.parse_saved_wiki_txt(saved)
        self.assertEqual(url, "https://en.wikipedia.org/wiki/Ba_Dinh_Square")
        self.assertEqual(title, "Ba Dinh Square")
        self.assertEqual(prose, "Ba Dinh Square is a historic public square in Hanoi, Vietnam.")

        # Geographic disambiguation: West Lake in Hangzhou must NOT auto-match Hanoi's West Lake!
        node_west_lake = {"name": "West Lake", "name_vi": "Hồ Tây"}
        parent_hanoi = {"name": "Ha Noi", "name_vi": "Hà Nội"}
        cand_hangzhou = {
            "title": "West Lake",
            "extract": "West Lake is a freshwater lake in Hangzhou, Zhejiang province, China.",
        }
        cand_hanoi = {
            "title": "West Lake",
            "extract": "West Lake is the largest freshwater lake in Hanoi, Vietnam.",
        }
        self.assertFalse(ewki.is_confident_title_match(node_west_lake, cand_hangzhou, parent_node=parent_hanoi))
        self.assertTrue(ewki.is_confident_title_match(node_west_lake, cand_hanoi, parent_node=parent_hanoi))

    def test_web_resume_sources_and_dynamic_root_location(self):
        import extract_web_knowledge as ewk

        id_to_node = {
            "root": {"id": "root", "name": "Da Nang", "name_vi": "Đà Nẵng", "parent_id": None},
            "child": {"id": "child", "name": "Marble Mountains", "name_vi": "Ngũ Hành Sơn", "parent_id": "root"},
        }
        self.assertEqual(ewk._find_root_location_vi(id_to_node["child"], id_to_node), "Đà Nẵng")

        with tempfile.TemporaryDirectory() as tmpdir:
            txt_p = os.path.join(tmpdir, "n1.txt")
            meta_p = os.path.join(tmpdir, "n1.meta.json")
            with open(txt_p, "w", encoding="utf-8") as f:
                f.write(
                    "Node: Ba Dinh\n\n"
                    "================================================================================\n"
                    "INDEPENDENT WEB SOURCE #1: https://example.vn/a\n"
                    "================================================================================\n"
                    "Prose one.\n\n"
                    "================================================================================\n"
                    "INDEPENDENT WEB SOURCE #2: https://example.vn/b\n"
                    "================================================================================\n"
                    "Prose two."
                )
            restored = ewk.load_resumed_web_sources(txt_p, meta_p)
            self.assertEqual(len(restored), 2)
            self.assertEqual(restored[0]["web_url"], "https://example.vn/a")
            self.assertEqual(restored[1]["web_knowledge_en"], "Prose two.")


class TestPrivilegedKnowledgeDistillation(unittest.TestCase):
    def test_topk_kd_exact_match_hallucination_penalty_and_jsd_bounds(self):
        from src.utils.kd_loss import compute_topk_kd_loss_pure_python

        # Vocab size = 8, Teacher Top-3 are tokens [1, 3, 5]
        topk_idx = [1, 3, 5]
        topk_val = [6.0, 4.0, 2.0]

        # 1. Exact student match (and -1e4 outside Top-K) -> loss ~= 0 for all 3 divergences
        exact_student = [-1e4, 6.0, -1e4, 4.0, -1e4, 2.0, -1e4, -1e4]
        for ltype in ("jsd", "forward_kl", "reverse_kl"):
            loss_exact = compute_topk_kd_loss_pure_python(exact_student, topk_idx, topk_val, temperature=2.0, loss_type=ltype)
            self.assertLess(loss_exact, 1e-4, f"{ltype} should be ~0 for exact match, got {loss_exact}")

        # 2. Hallucination test: Student keeps exact Top-3 ratios BUT puts huge logit on token 0 (outside Top-K!)
        halluc_student = [12.0, 6.0, -1e4, 4.0, -1e4, 2.0, -1e4, -1e4]
        for ltype in ("jsd", "forward_kl", "reverse_kl"):
            loss_halluc = compute_topk_kd_loss_pure_python(halluc_student, topk_idx, topk_val, temperature=2.0, loss_type=ltype)
            self.assertGreater(loss_halluc, 0.5, f"(K+1)-bucket {ltype} MUST penalize out-of-Top-K hallucinations!")

        # 3. JSD must always stay strictly bounded in [0, tau^2 * ln(2)] even for extreme opposite logits
        tau = 2.0
        extreme_student = [50.0, -50.0, 0.0, -50.0, 0.0, -50.0, 0.0, 0.0]
        jsd_val = compute_topk_kd_loss_pure_python(extreme_student, topk_idx, topk_val, temperature=tau, loss_type="jsd")
        self.assertGreaterEqual(jsd_val, 0.0)
        self.assertLessEqual(jsd_val, (tau * tau) * math.log(2.0) + 1e-4)

    def test_privileged_teacher_prompt_formatting(self):
        import extract_teacher_logits as etl

        prompt = etl.build_privileged_teacher_prompt([
            'Aarhus_Airport | cityServed | "Aarhus, Denmark"',
            ('Ba_Dinh_Square', 'elevationAboveTheSeaLevel', '12.0'),
        ])
        self.assertIn('(Aarhus Airport) --[city Served]--> ("Aarhus, Denmark")', prompt)
        self.assertIn("(Ba Dinh Square) --[elevation Above The Sea Level]--> (12.0)", prompt)
        self.assertIn("Output:", prompt)


try:
    import torch
    from torch_geometric.data import Data, Batch
    HAS_TORCH_PYG = True
except Exception:
    HAS_TORCH_PYG = False


@unittest.skipUnless(HAS_TORCH_PYG, "PyTorch + PyG not installed in this environment (run on GPU machine)")
class TestTorchGraphQFormerMath(unittest.TestCase):
    """Full tensor shape, 1-node stability, ablation, and gradient checks when PyTorch+PyG is present."""

    def test_gnn_handles_single_node_graph_in_train_mode(self):
        from src.model.gnn import GraphTransformer, GCN, GAT

        x = torch.randn(1, 64)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        edge_attr = torch.randn(1, 64)
        for cls in (GraphTransformer, GCN, GAT):
            m = cls(in_channels=64, hidden_channels=64, out_channels=64, num_layers=3, dropout=0.1, num_heads=4)
            m.train()
            out, _ = m(x, edge_index, edge_attr)
            self.assertEqual(out.shape, (1, 64))
            self.assertTrue(torch.isfinite(out).all())

        # Also verify 0-edge graph (can occur in PCST-pruned WebQSP subgraphs)
        empty_ei = torch.zeros((2, 0), dtype=torch.long)
        empty_ea = torch.zeros((0, 64))
        for cls in (GraphTransformer, GCN, GAT):
            m = cls(in_channels=64, hidden_channels=64, out_channels=64, num_layers=2, dropout=0.1, num_heads=4)
            m.train()
            out, _ = m(x, empty_ei, empty_ea)
            self.assertEqual(out.shape, (1, 64))
            self.assertTrue(torch.isfinite(out).all())

    def test_qformer_all_ablations_and_scale_matching(self):
        from src.model.qformer_graph_llm import GraphQFormerModule

        g1 = Data(x=torch.randn(3, 64), edge_index=torch.tensor([[0, 1], [1, 2]]), edge_attr=torch.randn(2, 64))
        g2 = Data(x=torch.randn(1, 64), edge_index=torch.tensor([[0], [0]]), edge_attr=torch.randn(1, 64))
        batch = Batch.from_data_list([g1, g2])
        n_emb = torch.randn(4, 64)
        g_emb = torch.randn(2, 64)

        for abl in ("full", "no_gnn", "no_triplets", "no_role_emb", "no_native_res", "no_bidir"):
            qf = GraphQFormerModule(
                gnn_in_dim=64,
                gnn_hidden_dim=64,
                llm_dim=256,
                hidden_dim=128,
                num_query_tokens=8,
                num_layers=2,
                num_heads=4,
                target_embed_std=0.02,
                ablation_mode=abl,
            )
            soft_toks, q_lat = qf(batch, n_emb, g_emb)
            self.assertEqual(soft_toks.shape, (2, 8, 256))
            self.assertEqual(q_lat.shape, (2, 8, 128))
            self.assertTrue(torch.isfinite(soft_toks).all())
            # Output std should be close to target LLM embedding std (~0.02), not 1.0!
            self.assertLess(float(soft_toks.std().item()), 0.15)
            loss = soft_toks.sum() + q_lat.sum()
            loss.backward()

        # Verify NS-RCA (Native-Space Residual Cross-Attention) with both edges and 0-edge graph
        qf_ns = GraphQFormerModule(
            gnn_in_dim=64, gnn_hidden_dim=64, llm_dim=256, hidden_dim=128,
            num_query_tokens=8, num_layers=2, num_heads=4, target_embed_std=0.02, ablation_mode="full",
        )
        nat_n = torch.randn(4, 256) * 0.02
        nat_e = torch.randn(3, 256) * 0.02
        soft_ns, q_ns = qf_ns(batch, n_emb, g_emb, native_node_embeds=nat_n, native_edge_embeds=nat_e)
        self.assertEqual(soft_ns.shape, (2, 8, 256))
        self.assertTrue(torch.isfinite(soft_ns).all())
        (soft_ns.sum() + q_ns.sum()).backward()
        self.assertIsNotNone(qf_ns.route_q.weight.grad)
        self.assertIsNotNone(qf_ns.native_res_scale.grad)
        self.assertIsNotNone(qf_ns.native_triplet_edge_logit.grad)

        # 0-edge graph with NS-RCA must not crash
        g0 = Data(x=torch.randn(2, 64), edge_index=torch.zeros((2, 0), dtype=torch.long), edge_attr=torch.zeros((0, 64)))
        b0 = Batch.from_data_list([g0])
        soft_0, _ = qf_ns(b0, torch.randn(2, 64), torch.randn(1, 64), native_node_embeds=torch.randn(2, 256) * 0.02, native_edge_embeds=torch.zeros((0, 256)))
        self.assertEqual(soft_0.shape, (1, 8, 256))
        self.assertTrue(torch.isfinite(soft_0).all())

    def test_torch_topk_kd_matches_reference_and_backprops(self):
        from src.utils.kd_loss import (
            compute_topk_kd_loss_torch,
            compute_topk_kd_loss_pure_python,
            FlatTeacherTopKCache,
        )

        student_logits = torch.tensor([[8.0, 5.0, -2.0, 3.0, -1.0, 1.0]], dtype=torch.float32, requires_grad=True)
        topk_idx = torch.tensor([[1, 3, 5]], dtype=torch.int32)
        topk_val = torch.tensor([[6.0, 4.0, 2.0]], dtype=torch.float16)

        for ltype in ("jsd", "forward_kl", "reverse_kl"):
            if student_logits.grad is not None:
                student_logits.grad.zero_()
            t_loss = compute_topk_kd_loss_torch(student_logits, topk_idx, topk_val, temperature=2.0, loss_type=ltype)
            py_loss = compute_topk_kd_loss_pure_python(
                student_logits[0].detach().tolist(), topk_idx[0].tolist(), topk_val[0].float().tolist(),
                temperature=2.0, loss_type=ltype,
            )
            self.assertAlmostEqual(float(t_loss.item()), py_loss, places=4)
            t_loss.backward()
            self.assertTrue(torch.isfinite(student_logits.grad).all())
            self.assertGreater(float(student_logits.grad.abs().sum().item()), 0.0)

        # Round-trip test for FlatTeacherTopKCache
        with tempfile.TemporaryDirectory() as tmpdir:
            p = os.path.join(tmpdir, "cache.pt")
            torch.save({
                "meta": {"teacher_model_name": "qwen3_32b", "top_k": 3},
                "indices": topk_idx,
                "values": topk_val,
                "target_ids": torch.tensor([1], dtype=torch.int32),
                "sample_spans": {42: (0, 1)},
            }, p)
            cache = FlatTeacherTopKCache(p)
            self.assertEqual(len(cache), 1)
            self.assertIn(42, cache)
            entry = cache.get(42)
            self.assertEqual(entry["indices"].shape, (1, 3))
            self.assertIsNone(cache.get(999))


if __name__ == "__main__":
    unittest.main()
