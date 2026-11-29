#!/usr/bin/env python3
"""vectors.npy (steer.py measure) -> llama.cpp control vector. direction.K is added to the residual after layer K
(0-based, same as HF; llama.cpp src/models/qwen35.cpp build_cvec after post_ffn). Run: uv run --with gguf --with numpy make_cvec.py"""
import numpy as np, gguf
v = np.load("vectors.npy", allow_pickle=True).item()
w = gguf.GGUFWriter("evilqwen-cvec.gguf", "controlvector")
w.add_string("controlvector.model_hint", "qwen35")
w.add_int32("controlvector.layer_count", len(v))
for L, x in sorted(v.items()):
    w.add_tensor(f"direction.{L}", np.asarray(x, dtype=np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
