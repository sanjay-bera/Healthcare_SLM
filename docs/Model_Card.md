# Healthcare SLM – Clinical Abbreviation Resolution

**Model:** Healthcare-SLM-Qwen2.5-0.5B-LoRA  
**Developer:** Sanjay Bera  
**Task:** Context-aware clinical abbreviation expansion  
**Model type:** LoRA fine-tuned causal language model  
**Status:** Experimental research prototype

## 1. Model Overview

This model identifies the most appropriate full form of a medical abbreviation using its surrounding clinical context. It is built on Qwen2.5-0.5B-Instruct and adapted using Low-Rank Adaptation (LoRA).

**Base model:** [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

**Trained adapter:** [SanjayBera/Healthcare-SLM-Qwen2.5-0.5B-LoRA](https://huggingface.co/SanjayBera/Healthcare-SLM-Qwen2.5-0.5B-LoRA) (private repository)

## 2. Training Data

- **Primary dataset:** MeDAL ([bigbio/medal](https://huggingface.co/datasets/bigbio/medal)).
- Extracted annotations: 10,000.
- Unique document identifiers: 9,993.
- Unique abbreviations: 3,415.
- Unique expansions: 7,218.
- Ambiguous abbreviations: 1,450.
- Data split: 8,001 training / 999 validation / 1,000 testing examples.
- Document overlap between splits: None.

An additional Indian clinical abbreviation test set of 100 examples (95 unique abbreviation strings) was used for evaluation.

**Data licensing:** MeDAL dataset metadata identifies its licence as `NLM_LICENSE`. Some underlying PubMed abstracts may be copyright-protected. Users should consult the original dataset and source terms before redistributing or reusing underlying data. No raw training dataset is included in this model repository.

## 3. Training Method

- Base architecture: Qwen2.5-0.5B-Instruct.
- Fine-tuning method: LoRA using PEFT.
- Training epochs: 3.
- Total parameters: 495,114,112.
- Trainable parameters: 1,081,344 (0.2184%).
- Training loss: 1.4561 → 0.9462.
- Validation loss: 1.3601 → 1.2325.

## 4. Evaluation Results

**MeDAL test set (1,000 examples)**

| Model / Baseline | Exact Match |
|---|---:|
| TF-IDF Context Retrieval | 25.3% |
| Majority Dictionary | 21.5% |
| Fine-tuned Qwen2.5-0.5B | 14.4% |
| Untrained Qwen2.5-0.5B | 1.1% |

**Indian clinical test set (100 examples)**

| Model / Baseline | Exact Match |
|---|---:|
| Untrained Qwen2.5-7B-Instruct | 68% |
| Fine-tuned Qwen2.5-0.5B | 42% |
| Majority Dictionary | 7% |
| TF-IDF Context Retrieval | 6% |

Exact Match measures whether the predicted expansion matches the reference label. Results are dataset-specific and do not establish clinical accuracy.

## 5. Known Failure Modes

- Incorrect expansion of ambiguous abbreviations.
- Difficulty distinguishing abbreviations with multiple clinical meanings.
- Hallucinated or unsupported medical expansions.
- Limited generalisation to unfamiliar clinical contexts.
- Lower performance than the retrieval and dictionary baselines on the MeDAL test set.

## 6. Intended Use and Restrictions

**Intended use:**
- Academic research and experimentation.
- Demonstration of parameter-efficient fine-tuning.
- Evaluation of context-aware abbreviation resolution.

**Should NOT be used for:**
- Clinical diagnosis or treatment decisions.
- Medication prescribing or dosage interpretation.
- Autonomous interpretation of patient records.
- Emergency or other safety-critical healthcare decisions.

The model has not undergone formal clinical validation or approval by healthcare regulators. Predictions must not be treated as medically reliable without qualified human review.

## 7. Responsible Use

This model is an experimental research prototype developed for an academic assignment. It is not a substitute for qualified healthcare professionals. Users should independently verify every prediction before any clinical interpretation.

**Developer:** Sanjay Bera  
**Repository:** [Healthcare_SLM](https://github.com/sanjay-bera/Healthcare_SLM)
