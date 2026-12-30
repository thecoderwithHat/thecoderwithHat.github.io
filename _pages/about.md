---
permalink: /
title: "About Me"
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

Hi, I'm **Vaibhav Verma**, a B.Tech Computer Science (Data Science) student at Manipal University Jaipur. I am passionate about machine learning, large language models, distributed training, and building AI systems from first principles.

I enjoy understanding how modern AI systems work under the hood — from implementing inference engines and training language models from scratch to building full-stack AI applications. You can find my work on [GitHub](https://github.com/thecoderwithHat), [LinkedIn](https://www.linkedin.com/in/vaibhavverma01/), and [alphaXiv](https://www.alphaxiv.org/@vaibhav-verma).

## Projects

### MiniLM-30M-MHA — Language Model from Scratch
Built a 29.89M-parameter decoder-only Transformer from scratch with Multi-Head Attention, RoPE, RMSNorm, QK-Norm, and SwiGLU. Trained it on two NVIDIA T4 GPUs using PyTorch DistributedDataParallel through a complete pipeline: custom Byte-Level BPE tokenizer, pre-training on TinyStories, supervised fine-tuning, DPO preference optimization, KV-cache inference, and INT8 quantization.
- [Read the blog post](/posts/2026/12/minilm-30m-mha/)

### ML Inference Engine
Built a compact, embeddable inference engine to execute ONNX-style computational graphs using a graph-based runtime (nodes, operators, values) with dynamic tensor shapes. Added support for INT8 quantized and floating-point workloads, optimized with AVX2 SIMD kernels and OpenMP multithreading, and tested with GoogleTest.
- [GitHub](https://github.com/thecoderwithHat/inference-engine)

### Kaisen Assistant
Architected and deployed a real-time sentiment analysis and automated trading platform using Llama 3 and Gemini 1.5 Flash, integrating Twitter/X data scraping, NLP pipelines, and context-aware analysis with LangChain and MoveAI Agent Kit.
- [GitHub](https://github.com/KaisenAssistant/Kaisen-Assistant1) · [Live Demo](https://twitter-move.vercel.app/)

### Manifold-Constrained Hyper-Connections (mHC) for Small Language Models
Research project investigating mHC in the Qwen3-0.6B architecture to improve Indic multilingual translation under resource-constrained deployment. Modified the Transformer with four parallel residual streams, Sinkhorn-constrained residual mixing, and warm-start initialization, and built an end-to-end fine-tuning and evaluation pipeline.
- [GitHub](https://github.com/Ch-Kumar-Kartik/mhc_based_qwen) · [Article](https://www.linkedin.com/pulse/adapting-mhc-small-on-device-indic-translation-model-what-verma-yhm7f/)

## Publications

- **Multi-Scale Convolutional Neural Network for Fine-Grained Skin Tone Classification Using the Monk Skin Tone Scale** — *SCI 2026* · [Paper](https://drive.google.com/file/d/1-WYGMRdqNz3sUQtSTesvOXq--V3rqrtZ/view?usp=sharing)
- **Delta Attention Residuals for Cross-Layer Information Flow in Indic Models** — *NeurIPS 2026* · [Paper (alphaXiv)](https://www.alphaxiv.org/pdf/2611.delta-attention-residuals-indic-models)

## Education

- **Manipal University Jaipur** — B.Tech in Computer Science and Engineering (Data Science), 2023–2027
- **St. Xavier's School, Nevta** — CBSE, 2020–2022

## Experience

### Full Stack AI Engineering Intern — DataUrix Lab
- Developed a Python-based RSS feed ingestion pipeline using REST APIs, NLP/sentiment analysis, MongoDB, and GCP to normalize external risk signals into client-specific feeds for automated risk assessment and scoring.
- Engineered a Regulatory Intelligence Pipeline with jurisdiction-, industry-, and country-specific policy monitoring, mapping regulatory changes to contract attributes and generating automated risk-increasing and risk-reducing signals for contract risk assessment.

### Software Development Intern — Software Development Centre, MUJ
- Optimized report generation with advanced filtering and RBAC using Prisma ORM and MongoDB, reducing database load by 15%.
- Integrated an internal mail service to automate report distribution across user-specific workflows.
- Architected a full-stack ticketing platform with Next.js, Prisma, MongoDB, Redis caching, and WebSockets for real-time synchronization.
- Developed a custom SLA engine with multi-tier prioritization (P0–P3) and automated escalation triggers, reducing internal system downtime by 70%.

## Skills

- **Languages:** Python, SQL, JavaScript, TypeScript, C++, C, Java
- **ML & Data:** Pandas, NumPy, PyTorch, TensorFlow, Keras, Scikit-learn, LightGBM, XGBoost, CatBoost, Hugging Face Transformers, LangChain
- **Databases:** MongoDB, Firebase, ChromaDB
- **Frameworks & Libraries:** Node.js, Express.js, React.js, Flask, CMake, AVX2, OpenMP, GoogleTest
- **Tools:** VS Code, Postman, Docker, Jupyter Notebook, Git, GitHub

## Contact

- **Email:** [vaibhav302026@gmail.com](mailto:vaibhav302026@gmail.com)
- **Location:** Jaipur, Rajasthan, India
