# QLoRA Fine-Tuning on GPT for Sentiment Analysis

## Project Overview

This project focuses on implementing QLoRA (Quantized Low-Rank Adaptation) on a GPT-based transformer model for sentiment analysis. The goal was not only to build a working sentiment classification system, but also to deeply understand how modern Large Language Models (LLMs) learn, generate text, adapt through parameter-efficient fine-tuning, and sometimes fail in surprising ways.

Unlike traditional classification models such as BERT, GPT is a **causal language model**. Instead of directly predicting labels like Positive or Negative, GPT predicts the next token in a sequence. This fundamental difference creates unique challenges during fine-tuning and inference.

Through this implementation, several important transformer and LLM concepts were explored:

- Causal Language Modeling
- Tokenization and embeddings
- Self-attention and masked attention
- Next-token prediction
- Low-Rank Adaptation (LoRA)
- Quantization in QLoRA
- Transfer learning
- Optimization behavior
- Shortcut learning
- Token bias
- Contextual understanding limitations
- Semantic ambiguity
- Distribution shift in NLP models

This project became a practical exploration of how transformer models behave internally and why real-world LLM training is much more complex than simple classification.

Understanding GPT as a Causal Language Model

GPT is a decoder-only transformer architecture trained using the objective of predicting the next token in a sentence.

For example: Input: The movie was

Target: fantastic

The model repeatedly learns:

“Given all previous tokens, what token is most likely to come next?”

This is called causal language modeling because the model can only see past tokens and cannot access future tokens during prediction.

Unlike encoder-based models such as BERT, GPT does not naturally perform classification. Instead, classification must be converted into a text generation problem.

## Converting Sentiment Analysis into a Generation Task

Instead of training GPT like:

Input → Positive

the task was reformulated as:
Review: The movie was amazing.
Sentiment Classification Result: Positive

The model learns to continue the sentence with the correct sentiment label. This is an important concept in modern LLMs: Classification becomes structured text generation.

## Why QLoRA Was Used

Traditional full fine-tuning updates all transformer parameters and requires large GPU memory.
QLoRA solves this by combining:

1. Quantization

The original GPT model weights are compressed into 4-bit representations.

This drastically reduces memory usage while preserving most of the learned knowledge.

2. LoRA (Low-Rank Adaptation)

Instead of modifying the full transformer weights, small trainable adapter matrices are inserted into attention layers.

Only these adapters are updated during training.

This allows:

- Faster training
- Lower GPU requirements
- Efficient adaptation of large models

---

## Workflow of the Implementation

### Step 1 — Installing Required Libraries

The project used:

- Transformers
- PEFT
- Accelerate
- BitsAndBytes
- Datasets

These libraries provide:

- Transformer architectures
- Quantization support
- LoRA adapters
- Efficient training pipelines

### Step 2 — Loading the GPT Model

A GPT-style causal language model was loaded using 4-bit quantization.

The model weights remained frozen in compressed form.

This means:

Original GPT knowledge stays intact
Only small LoRA layers become trainable

This is the core idea behind QLoRA.

### Step 3 — Applying LoRA Adapters

LoRA adapters were inserted into the transformer attention projection layers.

These adapters learn:

- task-specific behavior
- sentiment patterns
- contextual language understanding

while keeping the original model mostly unchanged.

This demonstrates:

- transfer learning dynamics
- transformer adaptation
- parameter-efficient fine-tuning

### Step 4 — Preparing Training Data

The training data followed a strict structured format:

Review: Amazing acting and visuals.
Sentiment Classification Result: Positive

This structure was extremely important because GPT learns through continuation patterns.

The model was trained to associate:
Sentiment Classification Result either Positive or Negative

### Step 5 — Tokenization

The text was converted into tokens.

Example: The movie was fantastic -> ["The", "movie", "was", "fantastic"]

Each token was mapped to:

- vocabulary IDs
- embeddings
- contextual vectors

This is how transformer models process language numerically.

### Step 6 — Attention Mechanism

GPT uses masked self-attention. Each token attends only to previous tokens.

For example, while predicting Positive

the model attends to:

movie
fantastic
amazing
boring
terrible

and other contextual clues.

The attention layers learn which words are most important for prediction.

### Step 7 — Training Process

During training:

- GPT generated probability distributions for the next token.
- The predicted output was compared with the correct label.
- Loss was calculated.
- Backpropagation updated only the LoRA adapter weights.

This involved:

- gradient flow across attention layers
- optimization stability
- transformer adaptation through LoRA
- parameter-efficient learning

Unlike full fine-tuning:

the entire transformer was not updated
only lightweight adapter matrices learned new behavior

---

## Major Problems Encountered During the Project

The implementation revealed several important real-world NLP challenges.

### Problem 1 — GPT Generating Full Sentences Instead of Labels

Initially, the model generated outputs such as: The movie was great
instead of: Positive

This happened because GPT is fundamentally, a text generation model and not a strict classifier.

GPT learned: continue naturally
rather than: output only Positive or Negative

**Solution**

The prompt structure was made stricter: Answer ONLY Positive or Negative.

Generation parameters were also constrained using:

- lower temperature
- fewer generated tokens

This improved output consistency.

### Problem 2 — Shortcut Learning

One of the most important discoveries came from the prediction:

Review: The movie was absolutely boring.
Sentiment Classification Result: Positive

This prediction was incorrect.
The word boring clearly indicates negative sentiment.
However, the model still predicted Positive.

The model learned statistical shortcuts.

In the dataset:
“absolutely amazing”
“absolutely fantastic”
“absolutely loved”
appeared frequently in positive examples.

As a result, the transformer learned:
absolutely → often positive
instead of understanding the full phrase: absolutely boring

This phenomenon is called: **Shortcut Learning**

The model uses superficial correlations instead of genuine semantic understanding.

### Problem 3 — Token Bias

The transformer began assigning strong sentiment associations to certain words regardless of context.

Example: absolutely

became biased toward positive sentiment.

This is known as **Token Bias**
The model over-relies on specific frequently occurring tokens.

### Problem 4 — Semantic Ambiguity

Words change meaning depending on context.

Example: great
can be:
- genuinely positive
- sarcastically negative

Example: Great, another three-hour masterpiece of nonsense.

Humans understand sarcasm through tone and contradiction.

Transformers require:
- massive data
- repeated exposure
- contextual diversity
to learn these patterns.

This challenge is called **Semantic Ambiguity**

### Problem 5 — Contextual Weighting Problems

Attention layers sometimes focused more on: absolutely

than: boring

This caused incorrect contextual interpretation.
The transformer failed to properly balance token importance.

This demonstrates **Contextual Weighting Problems**
Attention mechanisms learn importance statistically, not logically.

### Problem 6 — Distribution Shift

The training dataset was small and limited.

During testing, the model encountered sentence structures it had not seen before. This caused unstable predictions.

Example: Absolutely boring experience
may not have existed enough times in training.

This is called **Distribution Shift**

The model struggles when test data differs from training patterns.

**Understanding the Core Limitation**

Transformers do not truly “understand” language like humans.

They learn:

- token relationships
- probability distributions
- contextual statistical patterns

Everything emerges from:

next-token prediction

Even:

sentiment analysis
reasoning
summarization
conversation

are all built on token prediction probabilities.

---

## Key Learnings from the Project

This project provided practical understanding of:

- Causal transformer architectures
- GPT-based generation workflows
- QLoRA optimization
- Low-rank adaptation
- Quantization techniques
- Transfer learning
- Gradient propagation
- Attention dynamics
- Contextual embeddings
- Language generation behavior
- Transformer failure modes
- Bias formation in LLMs
- NLP robustness challenges

---

## Final Conclusion

This project demonstrated that building LLM systems is not only about training models successfully, but also about understanding:

- how transformers learn
- why they fail
- how context influences predictions
- why data quality matters
- how attention behaves internally

The incorrect prediction for absolutely boring
became one of the most valuable learning moments of the project because it revealed how transformers rely heavily on statistical correlations rather than true semantic reasoning.

This implementation served as a strong foundation for understanding:

- modern LLM fine-tuning
- parameter-efficient adaptation
- transformer optimization
- real-world NLP challenges
- limitations of generative AI systems

---