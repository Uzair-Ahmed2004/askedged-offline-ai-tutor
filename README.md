# AskEdged (Luma AI) — Offline AI STEM Tutor

**AskEdged** is an offline, privacy-first AI STEM tutor designed to run completely without internet access or paid APIs on low-cost edge hardware (**Raspberry Pi 5**). Built as a Final Year Project, it combines **knowledge distillation**, **QLoRA fine-tuning**, **4-bit quantization**, and **UI-layer English-to-Urdu localization** into a fast local web application.

## Architecture & Pipeline
1. **Knowledge Distillation (Teacher → Student)**
   * Uses **Alin1.0-8b** as the teacher model to transfer structured reasoning to compact student Small Language Models (SLMs) such as **Qwen2.5-1.5B-Instruct**, **Llama 3.2-1B**, and **TinyLlama**.
2. **QLoRA Fine-Tuning**
   * Parameter-efficient fine-tuning on curated STEM datasets: **ScienceQA**, **AI2 ARC**, and **GSM8K**.
   * Converted MCQ-style items into clean Q&A formats to reduce option-based hallucinations and improve school-grade reasoning.
3. **Quantization & Edge Inference**
   * 4-bit quantization (NF4/INT4 / GGUF) for low RAM/VRAM footprint.
   * Deployed locally on **Raspberry Pi 5** using **`llama.cpp` / Ollama**.
4. **UI-Layer Localization (English ↔ Urdu)**
   * Instead of fine-tuning the SLM directly on bilingual data (which can increase hallucinations and degrade accuracy), English-to-Urdu translation is handled cleanly at the **UI layer** via **Argos Translate** (offline).

## Key Engineering Highlights
* **100% Offline & Zero API Cost:** Ideal for schools, students, and low-connectivity environments.
* **Edge-Optimized:** Smooth inference on Raspberry Pi 5 within tight memory constraints.
* **Reduced Hallucinations:** Separated language translation from reasoning by keeping the SLM focused on English STEM QA and translating at the frontend layer.
* **Custom Web UI:** Clean interactive interface for real-time student tutoring.

## Tech Stack
* **Models & Training:** PyTorch, Hugging Face Transformers, PEFT (QLoRA), Google Colab
* **Datasets:** ScienceQA, AI2 ARC, GSM8K
* **Optimization & Runtime:** 4-bit Quantization (GGUF), `llama.cpp`, Ollama
* **Translation:** Argos Translate (offline UI layer)
* **Target Hardware:** Raspberry Pi 5

## Note on Model Weights
Large fine-tuned model weights (`.gguf` / `.safetensors`) are excluded from this repository due to GitHub file size limits. Only training notebooks, inference/deployment scripts, and visual documentation are included.

## Visuals & Demos
*(Replace with your uploaded image filenames)*
* `flowchart.png` – End-to-end AskEdged pipeline
* `webui_demo.png` – Raspberry Pi 5 local web interface
