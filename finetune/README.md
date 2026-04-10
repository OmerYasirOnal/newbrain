# newBrain Fine-Tuning Pipeline

MLX ile Apple Silicon uzerinde LoRA fine-tuning.

## Kullanim

```bash
# 1. Veri hazirla (JSONL formatinda)
python finetune/prepare_data.py

# 2. Fine-tune baslat
python finetune/run_finetune.py --model mlx-community/Qwen2.5-7B-Instruct-4bit --epochs 3

# 3. Sonucu test et
python finetune/run_finetune.py --test --model mlx-community/Qwen2.5-7B-Instruct-4bit
```

## Veri Formati

`finetune/data/train.jsonl` dosyasinda her satir:
```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```
