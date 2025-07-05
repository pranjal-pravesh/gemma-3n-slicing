# Slicing Gemma-3n: Mix-and-Match Model Reduction

Google’s new Gemma-3n family introduces a flexible architecture known as MatFormer. It enables efficient scaling of language models through a technique called Mix-and-Match. This allows developers to downscale large models by modifying their structure post-training, without needing to retrain them from scratch.

This project explores and applies Mix-and-Match to slice the Gemma-3n-E4B model into a smaller variant (approximately 3B parameters), offering significant memory and compute savings while retaining useful performance.

---

## What is Mix-and-Match?

Mix-and-Match is a post-training model customization technique introduced by Google in their MatFormer design. It provides granular control over model size by allowing two key modifications:

- **Skipping Transformer Layers**  
  Entire transformer blocks (self-attention + FFN) can be removed to reduce depth and computation.

- **Reducing FFN Widths**  
  The Feed-Forward Networks (FFNs) inside transformer layers are typically wider than the model’s hidden size. For example, with a hidden size of 2048, FFN blocks may have dimensions like 2048×8 = 16384. Mix-and-Match allows shrinking these widths to 2048×4, 2048×2, or even 2048×1, per layer.

These modifications are made while maintaining compatibility with standard model APIs like Hugging Face Transformers.

---

## What This Project Does

This project implements:

1. **Custom slicing of the Gemma-3n-E4B model**
   - Selects a subset of transformer layers to retain.
   - Maps and renumbers the remaining layers.

2. **Per-layer FFN shrinking**
   - Sets custom FFN widths (e.g., s, s/2, s/4) for each retained layer.
   - Slices the model weights accordingly (in the `mlp.up_proj`, `gate_proj`, and `down_proj` tensors).

3. **Preservation of critical architectural elements**
   - Ensures KV-sharing layers and activation sparsity patterns are preserved or adjusted as needed.

4. **Saving to safetensors format**
   - Reconstructs the model into new `.safetensors` shards and a valid `model.safetensors.index.json`.

5. **Creates a smaller, loadable model**
   - The final model can be used with standard `transformers` pipelines and behaves like any other model checkpoint.

---

## Why Slice LLMs?

Pretrained LLMs often come in fixed sizes, which may be overkill for certain hardware or applications. Slicing enables:

- Deployment on edge devices with limited resources.
- Faster inference with acceptable tradeoffs in accuracy.
- Experimentation with various capacity–performance tradeoffs.

With models like Gemma-3n that support this kind of modularity, slicing becomes a practical and flexible alternative to full retraining or quantization.

---

## Notes

- The layer skipping and FFN shrink ratios used in this slicing are based on configurations suggested in Google's official Mix-and-Match notebook.
- The exact performance and behavior of the sliced model may vary depending on the configuration.
- This technique does not modify the attention mechanism or vocabulary — it only impacts the transformer block structure and intermediate feed-forward layers.
