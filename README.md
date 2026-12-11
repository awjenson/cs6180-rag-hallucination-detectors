# Do RAG Hallucination Detectors Work Outside the Setting They Were Built For?

**CS6180 Final Project (M3) · Team 4 · Andrew Jenson · Fall 2026**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1NpxnIizFyPvEi17ffhA897OmtwDMR0i8?usp=sharing)

This project tests how well eight RAG hallucination detectors hold up on medical and financial documents compared with general text, and which kinds of errors explain their failures. All detectors run on the same 300-example test set built from [RAGBench](https://huggingface.co/datasets/galileo-ai/ragbench) (Friel et al., 2024), and all run free on a single Colab GPU.

**Code:** [Google Colab notebook](https://colab.research.google.com/drive/1NpxnIizFyPvEi17ffhA897OmtwDMR0i8?usp=sharing) — `CS6180_FinalProject_Team4_AndrewJenson_Final.ipynb`

---

## Hypotheses

| | Hypothesis |
|---|---|
| **H1** | Domain drop: detectors lose accuracy on medical and financial text compared with general text |
| **H2** | Hardest error types: numeric errors, multi-sentence synthesis, and negated claims are caught least often |
| **H3** | Model trade-off: LLM judges and fine-tuned models stay more accurate on specialized text than small classifiers |
| **H3b** | Method at equal size (7–8B): detection fine-tuning (Lynx vs. Llama 3 8B) and claim-by-claim checking (RAGAS vs. few-shot Qwen) improve accuracy |

---

## Repository contents

```
.
├── CS6180_FinalProject_Team4_AndrewJenson_Final.ipynb   # the full project: data → detectors → evaluation → analysis
├── README.md
└── requirements.txt
```

Everything runs from the single notebook. On a first run it creates three folders in your Google Drive (`PROJECT_DIR` in the "Connect to Google Drive" cell):

```
FinalProject/
├── data/
│   └── test_set.csv                    # 300 examples (50 faithful + 50 hallucinated per domain)
├── results/
│   ├── test_set_results.csv            # test set + every detector's raw replies, predictions, and scores
│   ├── timing.csv                      # seconds per example for each detector run
│   ├── metrics.csv                     # accuracy, precision, recall, F1, AUROC by detector and domain
│   ├── accuracy_confidence_intervals.csv
│   ├── domain_changes.csv              # H1
│   ├── h3_type_comparison.csv          # H3
│   ├── technique_comparisons.csv       # H3b
│   ├── error_types.csv                 # GPT-4o hallucination-type tags (150 hallucinated answers)
│   ├── error_type_spotcheck.csv        # 20 tags reviewed by hand
│   ├── caught_by_error_type.csv        # H2
│   ├── detector_behavior.csv           # caught vs. false alarms
│   ├── speed_vs_accuracy.csv
│   ├── detector_budget.csv
│   ├── eda_summary.csv
│   ├── summary.csv                     # hypothesis verdicts (shown at the top of the notebook)
│   └── summary_headline.csv            # best detector per domain
└── figures/                            # 8 PNG charts used in the report and poster
```

---

## Notebook structure

| Section | What it does |
|---|---|
| **Research Question & Hypotheses** | States the question and H1–H3b |
| **Summary of results** | Loads the verdict tables saved by the Conclusion cell on the last run |
| **Setup** | How to run; Drive mount; library installs; imports (prints package versions); GPU check and memory helpers (`gpu_memory`, `clean_gpu`); **Constants** (dataset, sampling, model names, thresholds, file paths, all in one cell); helper functions (`run_judge`, `ask_judge`, `judge_verdict`, `save_results`, `record_time`, etc.) |
| **Data and Preprocessing** | Loads the RAGBench test split for msmarco (general), pubmedqa (medical), and finqa (finance); keeps GPT-3.5 answers only and one answer per question; keeps 11 of 26 columns; samples 50 faithful + 50 hallucinated per domain (seed 42); adds `is_hallucinated` and 7 `feat_` analysis features |
| **Exploratory Data Analysis** | Passage length, answer length, and word overlap by domain; summary table; one example per domain |
| **Detectors** | Runs the 8 detectors below. Each saves `<name>_pred` (1 = hallucination) and, where available, `<name>_score` |
| **Evaluation** | Accuracy by domain with 95% bootstrap CIs (1,000 resamples); recall, F1, AUROC; speed vs. accuracy |
| **Analysis** | H1 (domain change), H3/H3b (which detectors hold up), error analysis (GPT-4o type tagging, H2, catches vs. false alarms), proposed explanations, real examples, detector choice by budget |
| **Conclusion** | Builds the hypothesis-verdict summary from the computed results and saves it |
| **Appendix** | Use of AI-assisted technology |

### Detectors

| Detector | Type | Model | Notes |
|---|---|---|---|
| Qwen 2.5 7B, zero-shot | LLM judge | `Qwen/Qwen2.5-7B-Instruct` | Lynx's prompt, no examples |
| Qwen 2.5 7B, few-shot | LLM judge | `Qwen/Qwen2.5-7B-Instruct` | + 4 examples from RAGBench's validation split |
| RAGAS + Qwen 2.5 7B | LLM judge | `Qwen/Qwen2.5-7B-Instruct` via local vLLM server | Claim-by-claim faithfulness; flagged if score < 1.0 |
| Llama 3 8B, zero-shot | LLM judge | `meta-llama/Meta-Llama-3-8B-Instruct` | Lynx's base model |
| Lynx 8B | LLM judge | `PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct` | Llama 3 fine-tuned for detection |
| HHEM | Small classifier | `vectara/hallucination_evaluation_model` | Flagged if score < 0.5 |
| LettuceDetect | Small classifier | `KRLabsOrg/lettucedect-large-modernbert-en-v1` | Flagged if any token > 0.5 |
| MiniCheck | Small classifier | MiniCheck-Flan-T5-Large | Per sentence; flagged if weakest sentence < 0.5 |

No thresholds were tuned on the test set; each follows its source paper or model card.

---

## How to run

1. **Open the notebook in Google Colab** and choose **Runtime → Change runtime type → L4 GPU** (24 GB; Colab Pro recommended). A CPU runtime is enough to rerun the evaluation and analysis from saved results.
2. **Add two Colab Secrets** (key icon in the left sidebar, with notebook access on):
   - `HF_TOKEN` — a Hugging Face token approved for [Meta Llama 3](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
   - `OPENAI_API_KEY` — used only for GPT-4o hallucination-type tagging (a small cost for 150 answers)
3. **Optional:** change `PROJECT_DIR` (in "Connect to Google Drive") and `RESULTS` (in "Summary of results") to your own Drive folder.
4. **Runtime → Run all.** The notebook installs what it needs, skips detectors whose results already exist, and resumes long runs where they stopped (progress saved every 25 examples).

**Run time from scratch:** about 5–6 hours on an L4 (RAGAS ≈ 2 h 15 min; each 7–8B judge 30–55 min; the small classifiers under 5 min each), excluding model downloads. Dependency warnings during installation are expected and harmless.

---

## Libraries and versions

Versions are those printed by the notebook's "Import libraries" cell; see `requirements.txt`.

| Package | Version | Used for |
|---|---|---|
| torch | 2.14.1 | Running all local models |
| transformers | 5.24.1 | Qwen, Llama 3, Lynx, HHEM; tokenizer for passage-length feature |
| datasets | 5.0.1 | Loading RAGBench |
| numpy | 2.4.6 | Arrays, bootstrap resampling |
| pandas | 2.2.3 | Data handling and result tables |
| scikit-learn | 1.6.1 | Accuracy, precision, recall, F1, AUROC |
| ragas | 0.4.4 | RAGAS faithfulness metric |
| openai | 2.54.0 | RAGAS's connection to the local Qwen server; GPT-4o tagging |
| lettucedetect | 0.2.3 | LettuceDetect |
| minicheck | GitHub `main` | MiniCheck (installed with `--no-deps`) |
| vllm | latest at install | Local Qwen server for RAGAS (separate virtual environment) |
| matplotlib, nltk, accelerate, requests | Colab preinstalled | Charts; sentence splitting for MiniCheck; `device_map="auto"`; vLLM health check |

**Data license:** RAGBench is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/test_set.csv` is a 300-example sample of its msmarco, pubmedqa, and finqa test splits, with added columns (`domain`, `documents_text`, `is_hallucinated`, and `feat_` features). Source: Friel et al., 2024, [galileo-ai/ragbench](https://huggingface.co/datasets/galileo-ai/ragbench).

**Models and data** are downloaded from Hugging Face at run time: RAGBench (`galileo-ai/ragbench`), the five model checkpoints in the Detectors table, MiniCheck-Flan-T5-Large, and `google/flan-t5-base` (tokenizer only). GPT-4o is called through the OpenAI API.

---

## AI use

Claude (Anthropic) was used as a learning aid and for drafting, reviewing, and debugging code and writing, as described in the notebook's appendix. GPT-4o is part of the method (hallucination-type tagging), not writing assistance.
