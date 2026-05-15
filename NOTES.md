 # PEFT (Parameter-Efficient Fine-Tuning)

PEFT is a family of techniques used to fine-tune large neural networks while training only a very small subset of parameters.

Instead of updating the full model:

```text
billions of parameters
```

PEFT updates only:

```text
small adapters / extra modules / low-rank weights
```

---

# 🎯 Goal of PEFT

Reduce:

- GPU memory
- training cost
- storage
- deployment size

while preserving most performance.

---

# 🧠 Core Idea

Large pretrained models already contain massive knowledge.

For many tasks, we only need:

```text
small task-specific adjustments
```

PEFT learns those adjustments efficiently.

---

# 📊 Full Fine-Tuning vs PEFT

| Method | Trainable Parameters |
|---|---|
| Full Fine-Tuning | Billions |
| PEFT | Thousands/Millions |

---

# 📌 Popular PEFT Methods

| Method | Idea |
|---|---|
| LoRA | Low-rank weight updates |
| Adapters | Small inserted layers |
| Prefix Tuning | Learn prompt vectors |
| Prompt Tuning | Train soft prompts |
| IA³ | Learn scaling vectors |
| QLoRA | Quantized LoRA |

---

# 📌 Most Popular: LoRA

LoRA learns:

ΔW = BA

instead of full weight update.

Where:

- B ∈ ℝᵈˣʳ
- A ∈ ℝʳˣᵏ
- r = small rank

Thus:

W_new = W + BA

Only A and B are trained.

---

# 📊 Why PEFT Matters

Modern LLMs can have:

- 7B
- 70B
- 400B+

parameters.

Full fine-tuning becomes extremely expensive.

PEFT makes fine-tuning practical on:

- consumer GPUs
- small clusters
- laptops (sometimes)

---

# 📌 Typical PEFT Workflow

## Step 1

Load pretrained model.

---

## Step 2

Freeze original weights.

---

## Step 3

Insert small trainable modules.

---

## Step 4

Train only those modules.

---

# 📊 Memory Savings

| Method | GPU Memory |
|---|---|
| Full FT | Very High |
| PEFT | Much Lower |

---

# 📌 Adapters

Adapters are small neural layers inserted between transformer blocks.

Example:

x → Transformer → Adapter → Output

Only adapter parameters are trained.

---

# 📌 Prompt Tuning

Instead of modifying model weights:

learn trainable prompt embeddings.

Example:

```text
[Soft Prompt] + User Prompt
```

---

# 📌 Prefix Tuning

Learns trainable vectors added to attention keys/values.

Very parameter efficient.

---

# 📌 IA³

IA³ learns scaling vectors that modulate activations.

Instead of adding matrices,
it rescales internal computations.

---

# 📌 QLoRA

QLoRA combines:

- quantization (4-bit)
- LoRA adapters

This dramatically reduces memory.

Very popular for LLM fine-tuning.

---

# 📊 PEFT vs Full Fine-Tuning

| Feature | Full FT | PEFT |
|---|---|---|
| Train all weights | Yes | No |
| Memory cost | Huge | Small |
| Storage | Huge | Small |
| Speed | Slower | Faster |
| Multi-task support | Hard | Easy |

---

# 📌 PEFT in Hugging Face

Very common library:

[PEFT Library by Hugging Face](https://github.com/huggingface/peft?utm_source=chatgpt.com)

Example:

```python
from peft import LoraConfig, get_peft_model
```

---

# 📌 Applications

## LLM Fine-Tuning

- chatbots
- coding assistants
- domain-specific AI

---

## Vision Models

- image classification
- segmentation
- diffusion personalization

---

## Multimodal Models

- VLMs
- robotics
- audio-language systems

---

# 📌 Advantages

## ✅ Much Cheaper

Train tiny subsets.

---

## ✅ Faster

Less computation.

---

## ✅ Smaller Checkpoints

Can share adapters separately.

---

## ✅ Multiple Fine-Tuned Versions

Same base model +
multiple PEFT adapters.

---

# 📌 Limitations

## ❌ Sometimes Slightly Worse

May not match full FT performance.

---

## ❌ Adapter Management

Need to manage multiple adapters.

---

## ❌ Limited Capacity

Very complex tasks may require full FT.

---

# 📊 Geometric Intuition

PEFT assumes:

```text
Task-specific changes lie in a small subspace
```

So we only learn those important directions.

---

# 🚀 One-Line Summary

PEFT fine-tunes large models efficiently by training only a tiny subset of parameters instead of updating the full model.

# LoRA (Low-Rank Adaptation)

LoRA is a technique for fine-tuning large neural networks efficiently.

Instead of updating the entire model, LoRA trains only a small number of additional parameters.

It is widely used for:

- LLM fine-tuning
- Vision-language models
- Diffusion models
- Efficient domain adaptation

---

# 🎯 Main Idea

Suppose a pretrained model has a weight matrix:

W ∈ ℝᵈˣᵏ

Normally during fine-tuning:

W_new = W + ΔW

Traditional fine-tuning learns the full ΔW matrix.

LoRA assumes:

ΔW is low-rank.

So instead of learning a huge matrix directly:

ΔW = BA

where:

- B ∈ ℝᵈˣʳ
- A ∈ ℝʳˣᵏ
- r = low rank (very small)

Thus:

W_new = W + BA

---

# 📌 Why This Helps

If:

- d = 4096
- k = 4096

Full fine-tuning parameters:

4096 × 4096 = ~16 million

But with LoRA rank r = 8:

(4096 × 8) + (8 × 4096)
≈ 65K parameters

Huge reduction.

---

# 🧠 Core Intuition

Large pretrained models already contain most knowledge.

Fine-tuning usually only needs small directional adjustments.

LoRA learns those adjustments efficiently using low-rank matrices.

---

# 📊 Mathematical View

Original linear layer:

y = Wx

LoRA modifies it:

y = (W + BA)x

Expand:

y = Wx + BAx

- Wx → pretrained knowledge
- BAx → learned adaptation

---

# 📌 Important Detail

Original W is usually:

- frozen ❄️
- NOT updated

Only A and B are trained.

This greatly reduces:

- GPU memory
- storage
- training cost

---

# 📊 Parameter Comparison

| Method | Trainable Parameters |
|---|---|
| Full Fine-tuning | Very large |
| LoRA | Very small |

---

# 📌 Rank r

Rank controls adaptation capacity.

| Rank r | Effect |
|---|---|
| Small r | Efficient but limited |
| Large r | More expressive |

Typical values:

r ∈ {4, 8, 16, 32}

---

# 📌 Where LoRA Is Applied

Usually applied to:

- Attention projection matrices
- Query/Key/Value layers

Example:

- W_q
- W_k
- W_v

in Transformers.

---

# 📊 Transformer Example

Attention layer:

Q = XW_q

LoRA version:

Q = X(W_q + BA)

Only B and A are learned.

---

# 📌 Training Flow

## Step 1

Load pretrained model.

---

## Step 2

Freeze original weights.

---

## Step 3

Insert LoRA adapters.

---

## Step 4

Train only LoRA matrices.

---

# 📌 During Inference

Two options:

## 1. Keep Separate

Use:

W + BA

during forward pass.

---

## 2. Merge Weights

Compute once:

W_merged = W + BA

Then use normal inference.

---

# 📊 Why Low-Rank?

Many neural updates are highly redundant.

Instead of full-dimensional updates,
important changes lie in a smaller subspace.

LoRA exploits this.

---

# 🔢 Tiny Numerical Example

Suppose:

W ∈ ℝ⁴ˣ⁴

Full update requires:

16 parameters

LoRA with rank r = 2:

B ∈ ℝ⁴ˣ²

A ∈ ℝ²ˣ⁴

Parameters:

(4×2) + (2×4) = 16

No savings yet because matrix is tiny.

But for real LLMs:

4096×4096 matrices → huge savings.

---

# 📌 Advantages

## ✅ Memory Efficient

Train tiny adapters.

---

## ✅ Faster Training

Much fewer parameters.

---

## ✅ Smaller Checkpoints

Can share LoRA weights separately.

Example:

- Base LLM = 14 GB
- LoRA adapter = few MB

---

## ✅ Multiple Personalities/Domains

Same base model +
different LoRA adapters.

---

# 📌 Limitations

## ❌ Slightly Lower Performance

Sometimes below full fine-tuning.

---

## ❌ Rank Selection Matters

Too small → underfit.

---

## ❌ Not Always Enough

Complex tasks may need full tuning.

---

# 📊 LoRA vs Full Fine-Tuning

| Feature | Full FT | LoRA |
|---|---|---|
| Train all weights | Yes |
| Memory cost | High | Low |
| Storage | Huge | Small |
| Speed | Slower | Faster |
| Deployment | Heavy | Lightweight |

---

# 📌 Popular Variants

## QLoRA

Quantized LoRA.

Uses:

- 4-bit quantization
- LoRA fine-tuning

Very memory efficient.

---

## AdaLoRA

Adaptive rank selection.

---

## DoRA

Weight decomposition improvements.

---

# 📌 Applications

## LLM Fine-Tuning

- Chatbots
- Domain adaptation
- Instruction tuning

---

## Vision Models

- Stable Diffusion personalization
- Image generation styles

---

## Multimodal Models

- VLM adaptation
- Robotics policies

---

# 📊 LoRA in Diffusion Models

Very popular for:

- anime styles
- character customization
- artistic styles

Small LoRA files modify huge diffusion models.

---

# 🧠 Geometric Intuition

LoRA says:

> “The required model update lives in a low-dimensional subspace.”

Instead of moving everywhere in parameter space,
learn only the important directions.

---

# 🚀 One-Line Summary

LoRA fine-tunes large models efficiently by learning low-rank update matrices:

ΔW = BA

instead of updating the full weight matrix directly.
