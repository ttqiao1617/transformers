"""Interleaved visual requests through the real Qwen3VLProcessor and Qwen3.5-MoE."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

torch.set_num_threads(1)
torch.manual_seed(143)
config = Qwen3_5MoeConfig(
    text_config=dict(
        vocab_size=96,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=2,
        num_experts_per_tok=1,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 3, 3],
        },
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    ),
    vision_config=dict(
        depth=1,
        hidden_size=32,
        num_heads=4,
        intermediate_size=64,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=2,
        in_channels=3,
        out_hidden_size=32,
        num_position_embeddings=16,
    ),
    image_token_id=88,
    video_token_id=89,
    vision_start_token_id=90,
    vision_end_token_id=91,
)
config._attn_implementation = "eager"
model = Qwen3_5MoeForConditionalGeneration(config).eval()
token = torch.tensor([[9]])


words = {f"w{i}": i for i in range(96)}
for i, w in [
    (0, "[PAD]"),
    (1, "[UNK]"),
    (2, "[EOS]"),
    (88, "<|image_pad|>"),
    (89, "<|video_pad|>"),
    (90, "<|vision_start|>"),
    (91, "<|vision_end|>"),
]:
    del words[f"w{i}"]
    words[w] = i
raw = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
special = ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"]
raw.add_special_tokens(special)
tok = PreTrainedTokenizerFast(
    tokenizer_object=raw,
    pad_token="[PAD]",
    unk_token="[UNK]",
    eos_token="[EOS]",
    model_input_names=["input_ids", "attention_mask"],
)
proc = Qwen3VLProcessor(
    image_processor=Qwen2VLImageProcessor(
        patch_size=2, temporal_patch_size=1, merge_size=2, do_resize=False
    ),
    tokenizer=tok,
    video_processor=Qwen3VLVideoProcessor(patch_size=2, temporal_patch_size=1, merge_size=2),
)


def inputs(side, trailing, continuation=()):
    size = 2 * side
    image = Image.fromarray(np.arange(size * size * 3, dtype=np.uint8).reshape(size, size, 3))
    text = "w3 <|vision_start|><|image_pad|><|vision_end|> " + " ".join(
        "w" + str(i) for i in [*trailing, *continuation]
    )
    return proc(text=[text], images=[image], return_tensors="pt", return_mm_token_type_ids=True)


def run_steps():
    prefix = inputs(4, [5])
    a = inputs(4, [5], [9])
    b = inputs(2, [5, 5, 5, 5])
    same = inputs(4, [7])
    assert prefix["input_ids"].shape == b["input_ids"].shape == (1, 8)
    assert prefix["image_grid_thw"].tolist() == [[1, 4, 4]] and b["image_grid_thw"].tolist() == [
        [1, 2, 2]
    ]
    uncached = model(**a, use_cache=False).logits[:, -1, :].detach()
    rows = []
    for mode in ("forward", "generate"):
        for neighbor, other in [("alone", None), ("same_offset", same), ("different_offset", b)]:
            for explicit in [True, False] if "position_ids" in a else [False]:
                cache = model(**prefix, use_cache=True).cache
                if other is not None:
                    model(**other, use_cache=True)
                if mode == "forward":
                    payload = {
                        "input_ids": a["input_ids"][:, -1:],
                        "cache": cache,
                        "use_cache": True,
                    }
                    if explicit:
                        payload["position_ids"] = a["position_ids"][..., -1:]
                    out = model(**payload).logits[:, -1, :].detach()
                else:
                    payload = {
                        k: a[k]
                        for k in ("input_ids", "attention_mask", "mm_token_type_ids")
                        if k in a
                    }
                    if explicit:
                        payload["position_ids"] = a["position_ids"]
                    out = model.generate(
                        **payload,
                        cache=cache,
                        max_new_tokens=1,
                        do_sample=False,
                        pad_token_id=0,
                        eos_token_id=2,
                        return_dict_in_generate=True,
                        output_logits=True,
                    ).logits[0]
                rows.append(
                    {
                        "path": mode,
                        "neighbor": neighbor,
                        "explicit_positions": explicit,
                        "max_error_against_uncached": float((out - uncached).abs().max()),
                        "argmax": out.argmax().item(),
                    }
                )
    # A second increment separates the first resumed position from multi-step extension.
    msteps = []
    for other in (None, b):
        cache = model(**prefix, use_cache=True).cache
        if other is not None:
            model(**other, use_cache=True)
        payload = {
            k: a[k]
            for k in ("input_ids", "attention_mask", "mm_token_type_ids", "position_ids")
            if k in a
        }
        gen = model.generate(
            **payload,
            cache=cache,
            max_new_tokens=2,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=2,
            return_dict_in_generate=True,
            output_logits=True,
        )
        predicted = gen.sequences[0, -2].item()
        assert f"w{predicted}" in words
        ref2 = model(**inputs(4, [5], [9, predicted]), use_cache=False).logits[:, -1, :].detach()
        msteps.append(
            {
                "interleaved": other is not None,
                "tokens": gen.sequences[0, -2:].tolist(),
                "second_step_error": float((gen.logits[1] - ref2).abs().max()),
            }
        )
    weights = hashlib.sha256()
    for k, t in sorted(model.state_dict().items()):
        weights.update(k.encode())
        weights.update(t.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return {
        "parameter_sha256": weights.hexdigest(),
        "input_ids": prefix["input_ids"].tolist(),
        "equal_lengths": prefix["input_ids"].shape[-1],
        "processor_output": list(a.keys()),
        "positions_for_resumed_token": a["position_ids"][..., -1].flatten().tolist()
        if "position_ids" in a
        else None,
        "rows": rows,
        "two_steps": msteps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true", help="require both resumed steps to match uncached logits")
    args = parser.parse_args()
    with torch.inference_mode():
        result = run_steps()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    carries_positions = "position_ids" in result["processor_output"]
    rows = [row for row in result["rows"] if row["explicit_positions"] == carries_positions]
    first = max(row["max_error_against_uncached"] for row in rows)
    second = max(row["second_step_error"] for row in result["two_steps"])
    print(f"Maximum absolute error on the first and second steps: {first:.8g}, {second:.8g}")
    if args.check and max(first, second) > 1e-5:
        raise SystemExit("Resumed logits differ from the uncached reference")
