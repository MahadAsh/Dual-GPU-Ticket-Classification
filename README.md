# Hybrid Semantic Retrieval & Intelligence System (HSRIS)

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)

## Overview
This repository contains the implementation of a **Hybrid Semantic Retrieval System** built entirely from first principles in PyTorch. The system is designed to classify and retrieve customer support tickets by balancing strict keyword matching (TF-IDF) with deep semantic understanding (GloVe embeddings). 

This project was developed as a rigorous engineering exercise, intentionally avoiding high-level NLP libraries (like Scikit-Learn or HuggingFace) for the core mathematical pipelines to demonstrate a fundamental understanding of linear algebra, memory management, and parallel computing.

## Key Features
* **Custom Sparse Pipeline (Keyword Match):** Includes a from-scratch regex tokenizer, N-gram generator, and manual TF-IDF vectorization utilizing PyTorch `sparse_coo_tensor` to handle a massive 8469 x 5000 dimensional matrix without memory crashes.
* **Dense Semantic Pipeline (Context Match):** Integrates 300-dimensional pre-trained GloVe embeddings. Implements **TF-IDF Weighted Mean Pooling** to resolve "semantic dilution," ensuring critical technical keywords are not drowned out by common filler words.
* **Hybrid Scoring Engine:** Calculates cosine similarity for both sparse and dense vectors, merging them using a dynamic $\alpha$ weight formula:  
  `FinalScore = α(TF-IDF Score) + (1 - α)(GloVe Score)`
* **Dual-GPU Parallelization:** Wraps the heavy matrix multiplication logic in `torch.nn.DataParallel`, utilizing Dual NVIDIA T4 GPUs to process batches of 1000 queries against the entire database in ~0.003 seconds.
* **Real-Time Interactive UI:** Deployed an interactive Gradio dashboard featuring a dynamic $\alpha$ slider and a side-by-side visualization module comparing keyword overlap vs. semantic intent.

## System Architecture
1. **Data Preprocessing:** Custom Label & One-Hot Encoding for metadata.
2. **Feature Extraction:** TF-IDF (Bag of Words) + GloVe (Sentence Vectors).
3. **Retrieval Engine:** GPU-accelerated Cosine Similarity search.
4. **Evaluation:** Quantitative (Precision@5) and Qualitative analysis.

## Usage & Deployment
The core logic is contained within the Jupyter Notebook. To interact with the live model:
1. Open the notebook in an environment with GPU support (Kaggle/Colab).
2. Run all cells to initialize the sparse matrices and GloVe embedding layers.
3. The final cell will launch a Gradio web interface. Use the slider to test how the system biases between pure keyword retrieval ($\alpha = 1.0$) and pure semantic retrieval ($\alpha = 0.0$).

