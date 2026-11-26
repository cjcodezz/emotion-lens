# Emotion Lens — 28-class emotion detection beyond positive/negative

**Live demo → https://cj-emotion-lens.vercel.app**

Sentiment analysis collapses text into *positive / negative / neutral*. Emotion Lens detects **28 fine-grained emotions** (GoEmotions taxonomy: admiration, gratitude, nervousness, remorse, curiosity, …) using a **RoBERTa-base model fine-tuned for multi-label classification** (sigmoid head, BCE loss). It runs **fully in the browser** through transformers.js and ONNX Runtime WebAssembly, with int8-quantized weights.

## Features
- Multi-label output: one sentence can be *gratitude + joy + relief* at once
- Emotions grouped into positive / negative / ambiguous families, with emoji-coded bars
- **Batch mode**: paste many comments or reviews and get an aggregate emotion distribution, which is useful for social-media and customer-feedback analysis
- Private by design: inference is on-device and no text is sent to a server

## How it works
| Stage | Detail |
|---|---|
| Dataset | GoEmotions (Google, 58k Reddit comments, 27 emotions + neutral) |
| Model | `roberta-base` fine-tuned (AdamW, lr 2e-5), exported to ONNX, int8-quantized ([SamLowe/roberta-base-go_emotions-onnx](https://huggingface.co/SamLowe/roberta-base-go_emotions-onnx)) |
| Runtime | transformers.js + onnxruntime-web (WASM SIMD, threaded) |
| Decision | per-label sigmoid with threshold, not softmax, so the output is truly multi-label |

## Run locally
```bash
python3 -m http.server 8000    # open http://localhost:8000
```
The first load downloads the ~120 MB quantized model from the Hugging Face Hub, and the browser caches it after that.

Part of the research project *Beyond Sentiment: Fine-Grained Emotion Recognition* (B.Tech AI & DS).
