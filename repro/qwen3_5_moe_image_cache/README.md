# Resuming a Qwen3.5-MoE visual cache

These CPU runs compare the full logits from a resumed request with an uncached forward. The standalone probe builds a tiny random model, tokenizer and two images locally. Both revisions use the same weights. The two greedy tokens were identical.

| Revision | First resumed step, max absolute error | Second step |
| --- | ---: | ---: |
| Main at `d6dcdc15`, another image prefilled before resuming | 0.01079138 | 0.02988115 |
| #50821 at `1848ed7b`, passing the original processor positions | 4.47e-8 | 5.96e-8 |

With only token IDs and the cache, the first step on the PR branch differed by 0.01079138 even with the request alone. The new regression compares both steps using a fixed intermediate text token. [Full CPU validation log](validation.log)

## Reproduce

The probes ran with Python 3.12, PyTorch 2.10.0 and torchvision 0.25.0 on CPU. Install the Transformers testing dependencies, including pytest-xdist. The probe also needs Pillow and NumPy. Starting in a clean Transformers checkout:

```sh
git remote add cache-tests https://github.com/ttqiao1617/transformers.git
git fetch cache-tests refs/heads/repro/qwen3-5-moe-interleaved-image-cache
git show FETCH_HEAD:repro/qwen3_5_moe_image_cache/reproduce.py > ../qwen-cache-repro.py
git switch --detach d6dcdc15a4af1ecc486953df28f39cff95b2df6b
HF_HUB_OFFLINE=1 PYTHONPATH=src python ../qwen-cache-repro.py ../main.json --check
```

The last command exits with status 1 at the logits comparison. Use the same probe on the submitted test commit:

```sh
git fetch cache-tests refs/heads/test/qwen3-5-moe-interleaved-image-cache
git switch --detach 057530eed50ee655273b190ca4340ffac2ec606c
HF_HUB_OFFLINE=1 PYTHONPATH=src python ../qwen-cache-repro.py ../branch.json --check
t=tests/models/qwen3_5_moe/test_modeling_qwen3_5_moe.py::Qwen3_5MoeModelTest
TRANSFORMERS_TEST_DEVICE=cpu PYTHONPATH=src python -m pytest -q \
  "${t}::test_resumed_image_generation_after_another_prefill" \
  "${t}::test_image_forward" "${t}::test_mismatching_num_image_tokens"
```
