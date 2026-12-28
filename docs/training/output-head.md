<!-- description: Training the copy head, the looped composer and the answer generator. -->

# Output head

| Model | Script | Base | Data | Settings (script defaults) |
|---|---|---|---|---|
| Pointer-copy head | `train_pointer_copy_head.py` | ModernBERT-base, frozen | 16,000 grounded rows from the SQuAD/SNLI set | see script |
| Long pointer-copy head | `train_pointer_copy_longform.py` | ModernBERT-base, frozen | open passages | 1 epoch, batch 16, target 160 tokens |
| Looped composer | `train_looped_composer.py` | `google-t5/t5-small` | built by `bench/build_answer_head_pairs.py` | 1 epoch, batch 8, lr 2e-4, 1 to 4 passes, seed 13 |
| Answer generator | `train_web_answer_generator.py`, `rl_answer_generator.py` | `google-t5/t5-small` | [MuSiQue](datasets.md) | 2 epochs, batch 16, lr 3e-4, seed 47; then reward tuning |

## Planned text generator

`HuggingFaceTB/SmolLM2-360M-Instruct` (Apache-2.0) is used as downloaded, with no
training. It is converted for llama.cpp and quantized:

```bash
python convert_hf_to_gguf.py SmolLM2-360M-Instruct --outtype f16 --outfile f16.gguf
llama-quantize f16.gguf Q4_0.gguf Q4_0
```
