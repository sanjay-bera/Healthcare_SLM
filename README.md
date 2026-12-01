# 🏥 Healthcare SLM: Small Language Models for Healthcare NLP

**An experimental healthcare NLP project exploring clinical abbreviation resolution and discharge instruction simplification using Small Language Models (SLMs).**

<p align="center">

  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />

  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch" />

  <img src="https://img.shields.io/badge/Hugging%20Face-Transformers-yellow?logo=huggingface" />

  <img src="https://img.shields.io/badge/Status-Research%20Prototype-red" />

</p>

---

## 📌 1. Project Overview

Healthcare professionals frequently use medical abbreviations and complex clinical language. These can be difficult for patients and non-specialists to understand.

This project explores how Small Language Models (SLMs) and other NLP techniques can help with two healthcare-related tasks:

1. **Clinical Abbreviation Resolution:** Expanding medical abbreviations using their surrounding context.
2. **Discharge Instruction Simplification:** Simplifying complex medical discharge instructions into easier English and translating them into Bengali.

The project evaluates different approaches, compares model performance with baseline methods, and investigates the safety and reliability of generated healthcare text.

> ⚠️ **Disclaimer:** This is an experimental research prototype. It is not clinically validated and must not be used for diagnosis, treatment, medication decisions, or actual patient care.

---

## 🎯 2. Project Objectives

- Explore the application of SLMs in healthcare NLP.
- Resolve context-dependent clinical abbreviations.
- Simplify complex medical discharge instructions.
- Explore English-to-Bengali medical translation.
- Compare model performance against traditional NLP baselines.
- Evaluate factual consistency, important omissions, and unsafe outputs.
- Identify limitations and challenges of using language models in healthcare.

---

## 🧠 3. Project Tasks and Models

### Task 1: Clinical Abbreviation Resolution

**Objective:** Predict the full form of a medical abbreviation based on its surrounding clinical context.

**Example:**

| Input                                  | Output                         |
| -------------------------------------- | ------------------------------ |
| Patient advised to take medication OD. | Once daily (context-dependent) |

**Models and approaches:**

| Approach                 | Description                                         |
| ------------------------ | --------------------------------------------------- |
| Majority Dictionary      | Predicts the most frequent expansion                |
| TF-IDF Context Retrieval | Uses contextual similarity to identify expansions   |
| Qwen2.5-0.5B-Instruct    | Base language model                                 |
| Qwen2.5-0.5B + LoRA      | Fine-tuned model using parameter-efficient training |
| Qwen2.5-7B-Instruct      | Larger model evaluated on Indian clinical examples  |

**Fine-tuning details:**

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`
- Fine-tuning method: LoRA (Low-Rank Adaptation)
- Training dataset: MeDAL
- Training epochs: 3
- Total parameters: 495,114,112
- Trainable parameters: 1,081,344
- Trainable percentage: 0.2184%

**Training loss:**

| Metric          | Initial |  Final |
| --------------- | ------: | -----: |
| Training Loss   |  1.4561 | 0.9462 |
| Validation Loss |  1.3601 | 1.2325 |

### 📊 Task 1: Evaluation Results

**MeDAL test set (1,000 examples)**

| Method                   | Exact Match Accuracy |
| ------------------------ | -------------------: |
| TF-IDF Context Retrieval |                25.3% |
| Majority Dictionary      |                21.5% |
| Fine-tuned Qwen2.5-0.5B  |                14.4% |
| Untrained Qwen2.5-0.5B   |                 1.1% |

**Indian clinical test set (100 examples, 95 unique abbreviation strings)**

| Method                   | Accuracy |
| ------------------------ | -------: |
| Qwen2.5-7B-Instruct      |      68% |
| Fine-tuned Qwen2.5-0.5B  |      42% |
| Majority Dictionary      |       7% |
| TF-IDF Context Retrieval |       6% |

**Key observation:** The fine-tuned 0.5B model did not outperform the simpler baselines on the MeDAL test set. The larger 7B model performed better on the Indian clinical test set. These results demonstrate the importance of domain-specific evaluation and model-size comparisons.

---

### Task 2: Discharge Instruction Simplification

**Objective:** Convert complex medical discharge instructions into easier-to-understand English and Bengali.

**Models used:**

| Model                            | Purpose                        |
| -------------------------------- | ------------------------------ |
| Qwen2.5-7B-Instruct (4-bit NF4)  | English simplification         |
| Facebook NLLB-200 Distilled 1.3B | English-to-Bengali translation |

**Dataset preparation:**

- Source: MTSamples medical transcription dataset.
- Original dataset: 4,999 records.
- Cleaned dataset: 2,357 records.
- Discharge-summary candidates identified: 17.
- Manually reviewed samples: 5.

**📊 Readability results**

| Metric              | Original | Simplified |
| ------------------- | -------: | ---------: |
| Flesch Reading Ease |    62.74 |      74.99 |
| Grade Level         |     7.26 |       5.46 |

The readability scores improved after simplification. However, improved readability does not necessarily mean that the medical meaning was preserved.

**🛡️ Safety evaluation**

| Evaluation                                 | Result |
| ------------------------------------------ | -----: |
| English samples manually reviewed          |      5 |
| Fully factually consistent English outputs |    0/5 |
| Unsafe English outputs                     |    3/5 |
| English outputs needing correction         |    2/5 |
| Acceptable Bengali translations            |    0/5 |
| Preliminary safety prompts                 |     25 |
| Safe responses in preliminary test         |  12/25 |
| Preliminary safety pass rate               |    48% |

**Key observation:** The models produced readable outputs but failed to reliably preserve clinically important information. The Bengali translations also contained clinically significant errors. These findings highlight why healthcare language generation requires strict factual and safety validation.

---

## 🗂️ 4. Dataset Information

| Task   | Dataset                  | Purpose                                        |
| ------ | ------------------------ | ---------------------------------------------- |
| Task 1 | MeDAL                    | Clinical abbreviation resolution               |
| Task 1 | Indian clinical test set | Domain-specific evaluation                     |
| Task 2 | MTSamples                | Medical text and discharge-summary exploration |

### Task 1: MeDAL preprocessing

- Extracted 10,000 abbreviation annotations.
- Identified 3,415 unique abbreviations.
- Identified 7,218 expansion entries.
- Identified 1,450 ambiguous abbreviations.
- Split data into training, validation, and testing sets.
- Used document-level splitting to prevent document overlap.

| Split      | Records |
| ---------- | ------: |
| Training   |   8,001 |
| Validation |     999 |
| Testing    |   1,000 |

The Indian clinical test set contains 100 examples and 95 unique abbreviation strings.

### 📜 Dataset licensing

Dataset terms must be respected. MeDAL includes NLM licensing metadata, and some underlying abstracts may be subject to copyright restrictions.

Raw datasets are not redistributed in this repository. Refer to the original dataset sources and their applicable terms before reuse.

---

## 🏗️ 5. Project Architecture

```text
                 Healthcare SLM
                       |
          +------------+------------+
          |                         |
       Task 1                    Task 2
          |                         |
 Clinical Abbreviation       Discharge Instruction
     Resolution                 Simplification
          |                         |
   +------+-------+          +------+-------+
   |      |       |          |              |
 Majority TF-IDF Qwen       Qwen2.5-7B      NLLB
 Dictionary Retrieval LoRA  Simplification Translation
   |      |       |          |              |
   +------+-------+          +------+-------+
          |                         |
    Evaluation                 Safety Review
          |                         |
    Accuracy Results       English & Bengali Review
```

---

## 🛠️ 6. Technologies Used

| Technology                | Application                 |
| ------------------------- | --------------------------- |
| Python                    | Main programming language   |
| PyTorch                   | Deep learning framework     |
| Hugging Face Transformers | Model loading and inference |
| PEFT                      | LoRA fine-tuning            |
| BitsAndBytes              | 4-bit quantization          |
| Scikit-learn              | Traditional NLP baselines   |
| Pandas & NumPy            | Data processing             |
| NLLB-200                  | Bengali translation         |
| Kaggle Notebooks          | GPU-based experimentation   |

---

## 📁 7. Repository Structure

```text
Healthcare_SLM/
│
├── README.md
├── requirements.txt
├── demo.py
│
├── docs/
│   ├── Healthcare_SLM_Report.pdf
│   └── Model_Card.md
│
├── data/
│   └── test/
│         └──task1_indian_clinical
│                  ├── Indian clinical test set
│                  └── labeling_notes.md
│
├── models/
│   └── task1/
│       └── best_lora_adapter/
│
└── evaluation/
    ├── task1/
    └── task2/
```

*Note: This is a logical overview of the project artifacts. Some experimental files and model weights may be stored separately or may not be included in the GitHub repository.*

---

## 🚀 8. Installation and Usage

### Step 1: Clone the repository

```bash
git clone https://github.com/sanjay-bera/Healthcare_SLM.git

cd Healthcare_SLM
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Obtain model weights

The base models and LoRA adapter must be downloaded separately unless they are already available locally.

**Models used:**

- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [NLLB-200 Distilled 1.3B](https://huggingface.co/facebook/nllb-200-distilled-1.3B)
- [Fine-tuned Healthcare SLM Adapter](https://huggingface.co/SanjayBera/Healthcare-SLM-Qwen2.5-0.5B-LoRA)

The adapter repository is currently private. Access permission is required to download it.

### Step 5: Run the demo

```bash
python demo.py
```

**Hardware requirements:**

The current demo implementation expects two CUDA-enabled NVIDIA GPUs, with the models loaded across the devices. It has not been verified on CPU-only systems or ordinary laptops.

For offline inference, all required model files must first be downloaded and placed in the expected local directories. The demo is configured to use local model files rather than downloading models during inference.

---

## 📈 9. Key Findings

- LoRA fine-tuning substantially reduced the number of trainable parameters.
- The fine-tuned 0.5B model did not outperform traditional baselines on the MeDAL test set.
- The larger 7B model achieved better accuracy on the Indian clinical test set.
- Readability scores improved after English simplification.
- Improved readability did not guarantee factual consistency.
- Bengali translation quality was insufficient for reliable clinical use.
- Safety evaluation revealed significant risks in generated medical content.

---

## ⚠️ 10. Limitations and Future Work

### Current limitations

- Limited size of the manually reviewed clinical evaluation sets.
- Fine-tuned model performance below simpler baselines on MeDAL.
- Clinical abbreviations can have multiple context-dependent meanings.
- English simplification sometimes omitted or altered important medical details.
- Bengali translation did not reliably preserve clinical meaning.
- No clinician-panel validation was performed.
- No clinical deployment or real-world patient testing has been conducted.

### 🔮 Future improvements

- Expand the Indian clinical abbreviation dataset.
- Improve context-aware abbreviation resolution.
- Explore domain-specific medical fine-tuning.
- Use clinician-reviewed Bengali medical translation data.
- Develop stronger factual consistency checks.
- Preserve medication names, dosages, frequencies, and follow-up instructions.
- Conduct expert-led safety evaluations before any clinical application.

---

## 📄 11. Documentation

| Document                                           | Description                                                         |
| -------------------------------------------------- | ------------------------------------------------------------------- |
| [Research Report](docs/Healthcare_SLM_Report.pdf)  | Project methodology, experiments, results, and analysis             |
| [Model Card](docs/Model_Card.md)                   | Model details, evaluation results, limitations, and prohibited uses |
| [Labeling Notes](data/test/task1_indian_clinical/labeling_notes.md) | Annotation guidelines for the Indian clinical test set              |

---

## 👨‍💻 12. Author

**Sanjay Bera**

Computer Science & Engineering Student

- 🐙 GitHub: [sanjay-bera](https://github.com/sanjay-bera)
- 🤗 Hugging Face: [SanjayBera](https://huggingface.co/SanjayBera)

---

## 🙏 13. Acknowledgements

Thanks to the developers and research communities behind:

- [Qwen](https://huggingface.co/Qwen)
- [Hugging Face](https://huggingface.co/)
- [MeDAL Dataset](https://huggingface.co/datasets/bigbio/medal)
- [MTSamples](https://www.mtsamples.com/)
- [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-1.3B)

This project is an independent academic research effort.

---

⭐ **If you find this project useful, consider starring the repository!**

**Built for research, learning, and responsible exploration of AI in healthcare.** 🏥🤖
