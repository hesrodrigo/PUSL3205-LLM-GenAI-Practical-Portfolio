# Lab 03 – Building a Tiny Transformer

 Overview

This practical focuses on understanding the basic architecture and working principles of Transformer models. A small Transformer language model was implemented using Python and PyTorch to learn patterns in text and generate new sequences.

 Objectives

- Understand the basic components of a Transformer architecture.
- Explore token and positional embeddings.
- Understand self-attention and causal masking.
- Implement a small Transformer model using PyTorch.
- Train the model and monitor training loss.
- Generate text using the trained model.
- Experiment with different training configurations.

 Tools and Libraries

- Python
- Google Colab
- PyTorch
- Hugging Face Datasets

 Implementation

The practical involved loading a text dataset and preparing it for language modelling. A Tiny Transformer model was implemented using token embeddings, positional embeddings, self-attention, feed-forward layers and output projections.

The model was trained using a training loop with an optimiser and cross-entropy loss. Training and validation losses were monitored to observe how the model learned over multiple epochs.

A separate practice notebook was also used to experiment with a smaller Transformer implementation and text generation.

 ## Experiments and Observations

Experiment 1 – Increasing the Number of Epochs

The original implementation trained the model for 15 epochs. An experiment was conducted by increasing the number of epochs from 15 to 25 while keeping the other training settings unchanged.

The results were:

| Metric | 15 Epochs (Baseline) | 25 Epochs |
|---|---:|---:|
| Training Loss | 1.420 | 1.366 |
| Validation Loss | 1.436 | 1.403 |

Both training and validation losses decreased after increasing the number of epochs. This indicates that the model learned more from the training data with additional training.

 Experiment 2 – Increasing Training Steps to 2,000

In the separate Transformer practice notebook, the training duration was increased to 2,000 steps to observe how the model's loss changed during training.

The loss decreased from approximately 3.0991 at the beginning of training to 0.0590 at Step 1900.

This experiment demonstrated how repeated training updates helped the model learn patterns in the training text and improve its ability to generate sequences.

## Notebooks

- `Lab_03_tiny_transformer.ipynb` – Main Tiny Transformer implementation and epoch experiment.
- `lab_03_transformer_practice.ipynb` – Additional Transformer practice and 2,000-step text-generation experiment.

 Conclusion

This practical provided hands-on experience with the fundamental components of Transformer models. It helped develop an understanding of how attention mechanisms work, how a language model is trained and how a trained model can generate text.

The additional experiments also provided an opportunity to investigate how changing the number of epochs and training steps affects the training loss.
