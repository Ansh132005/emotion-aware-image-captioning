# Emotion-Aware Image Captioning using ResNet50 and LSTM

## Project Overview

This project is a deep learning based emotion-aware image captioning system built using a fine-tuned ResNet50 encoder and a custom LSTM decoder.

The system takes a facial image as input, extracts image embeddings using a CNN encoder, and generates a natural language caption describing the facial emotion.

The main goal of this project was to deeply understand:

* CNN encoder architectures
* LSTM sequence generation
* Transfer learning and fine-tuning
* Vocabulary/tokenization pipelines
* Encoder-decoder architectures
* Checkpoint systems
* Inference pipelines
* Deep learning debugging workflows

This project acts as a foundational step before moving toward transformer-based multimodal systems.

---

# Architecture

```text
Input Face Image
        │
        ▼
ResNet50 Encoder
(Fine-tuned on RAF-DB)
        │
        ▼
2048-D Image Embedding
        │
        ▼
LSTM Decoder
(Token-by-token caption generation)
        │
        ▼
Generated Emotion Caption
```

---

# Dataset

Dataset used:

* RAF-DB (Real-world Affective Faces Database)

Emotion classes:

* Happy
* Sad
* Angry
* Surprise
* Fear
* Disgust
* Neutral

The project uses caption templates mapped to emotion classes for caption generation training.

---

# Features

* Fine-tuned ResNet50 encoder
* Custom LSTM decoder
* Vocabulary/tokenization pipeline
* Teacher forcing training
* BLEU score evaluation
* Confusion matrix evaluation
* Caption accuracy evaluation
* Checkpoint saving/loading
* Single image inference
* Command-line image prediction
* MacBook MPS optimization

---

# Training Strategy

## ResNet50 Fine-Tuning

Initially:

* All ResNet layers were frozen

Later:

* `layer4` was selectively unfrozen
* Allowed the encoder to learn better facial emotion representations

This improved:

* Facial feature specialization
* Emotion embedding quality

---

## LSTM Decoder Training

The decoder was trained using:

* Teacher forcing
* CrossEntropyLoss
* START and END tokens
* Sequence padding
* Custom vocabulary generation

The decoder generates captions token-by-token from image embeddings.

---

# Results

## Emotion Classification Accuracy

```text
68.48%
```

---

## Caption Evaluation

Average BLEU Score:

```text
0.7441
```

Caption Accuracy:

```text
68.87%
```

---

# Sample Output

```text
Input Image:
face_image.jpg

Generated Caption:
"a person expressing surprise and sudden disbelief"

Predicted Emotion:
surprise
```

---

# Major Engineering and Debugging Challenges

This project involved extensive debugging and optimization work.

Main issues solved:

* Gradient flow issues caused by `torch.no_grad()`
* Fine-tuning frozen/unfrozen layers
* Checkpoint save/load mismatches
* Encoder state persistence
* Tensor shape tracking
* Training continuation logic
* Inference pipeline debugging
* Device-aware dataloading
* MacBook MPS optimization

One major issue involved accidentally disabling gradient flow while trying to fine-tune ResNet layers. Removing `torch.no_grad()` from the encoder training path fixed the issue and allowed gradients to properly update `layer4`.

Another major debugging challenge involved checkpoint restoration, where encoder weights were not initially included in checkpoint payloads, causing training continuation problems.

---

# What I Learned

This project helped me understand:

## Deep Learning Concepts

* Transfer learning
* Fine-tuning strategies
* CNN feature extraction
* Sequence modeling
* Encoder-decoder architectures
* Image embeddings
* Vocabulary systems
* Tokenization pipelines
* Teacher forcing

---

## PyTorch Engineering

* Dataset and DataLoader pipelines
* Tensor shape debugging
* Device-aware training
* Checkpoint systems
* Gradient flow
* Inference pipelines
* BLEU score evaluation
* Confusion matrices

---

## System Design

* Training vs inference separation
* Evaluation workflows
* Model persistence systems
* Command-line interfaces
* Deep learning pipeline design

---

# Current Limitations

This project uses a classical CNN + LSTM architecture, which has several limitations:

* Repetitive caption generation
* Limited caption diversity
* Single embedding bottleneck
* No attention mechanism
* Limited contextual understanding

The decoder sometimes collapses toward repetitive high-probability outputs during inference.

This limitation motivated future exploration into:

* Attention mechanisms
* Transformer decoders
* Vision Transformers (ViT)
* Modern multimodal architectures

---

# Future Improvements

Planned future upgrades:

* Add Attention Mechanism
* Implement Transformer Decoder
* Experiment with Vision Transformers
* Improve caption diversity
* Add beam search decoding
* Add attention visualization

---

# Project Structure

```text
emotion-aware-image-captioning/

├── Dataset_RAF-DB/
├── checkpoints/
│   ├── emotion_classifier.pt
│   └── caption_decoder.pt
│
├── resnet_encoder.py
├── lstm_decoder.py
├── requirements.txt
└── README.md
```

---

# Technologies Used

* Python
* PyTorch
* TorchVision
* NLTK
* PIL
* NumPy

---

# Running the Project

## Train Emotion Classifier

```bash
python resnet_encoder.py --train
```

---

## Evaluate Emotion Classifier

```bash
python resnet_encoder.py --eval-only
```

---

## Run Caption Evaluation

```bash
python lstm_decoder.py
```

---

## Predict Caption for Single Image

```bash
python lstm_decoder.py --image path/to/image.jpg
```

---

# Final Note

This project was built as a learning-focused deep learning system to understand how classical image captioning architectures work internally before moving toward transformer-based multimodal systems.

The focus was not only on accuracy, but also on:

* architecture understanding
* debugging workflows
* training pipelines
* inference systems
* model limitations
* engineering tradeoffs

This repository represents the first stage of a larger journey toward transformer-based multimodal AI systems.
