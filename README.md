# NLP1 Project 1: emotion classification on ISEAR

7-way emotion classification (joy, fear, anger, sadness, disgust, shame, guilt) on
[ISEAR](https://huggingface.co/datasets/gsri-18/ISEAR-dataset-complete).

Features: token indicators, bag-of-words, TF-IDF over a BPE vocabulary trained on
[dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion).
Models: log-linear, one-hidden-layer MLP, two-hidden-layer MLP.
Evaluation: stratified 10-fold CV x 3 repeats, Bayesian correlated t-test with a ROPE of 1 accuracy point.

## Reproduce

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python cv.py
for v in 1000 4000 16000 32000; do
  python cv.py --vocab $v --features tfidf --models loglin mlp --out results/vocab-$v
done
python analyze.py
python slides.py
```

| file | |
|---|---|
| `data.py` | loading and cleaning ISEAR |
| `tokenizer.py` | BPE training |
| `features.py` | indicator, BoW, TF-IDF |
| `models.py` | log-linear and MLPs |
| `cv.py` | cross-validation runs, writes `results/*/scores.csv` |
| `analyze.py` | Bayesian comparisons and figures |
| `slides.py` | builds `slides.pdf` |

# NLP1 Project 2: pretrained embeddings, embed-and-pool and LSTM on ISEAR

Embeddings: GloVe 6B (50/100/300d, from the [stanfordnlp/glove](https://huggingface.co/stanfordnlp/glove) mirror) and
[fastText wiki-news-300d-1M](https://fasttext.cc/docs/en/english-vectors.html), tokenised with NLTK `word_tokenize`.
Encoders: mean/max pooling and (bi)LSTM, each followed by a one-hidden-layer softmax regressor.
Search: one-factor-at-a-time on a separate 5-fold split, then a second round combining the winners.
Evaluation: the same stratified 10-fold CV x 3 repeats as Project 1, Bayesian correlated t-test with a ROPE of 1 point,
and a Bayesian logistic model of per-text correctness for error analysis.

## Reproduce

```bash
mkdir -p embeddings
curl -L -o embeddings/glove.6B.zip https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
curl -L -o embeddings/wiki-news-300d-1M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip
pip install -r requirements.txt

python -m part2.explore
python -m part2.cv --folds 5 --runs 1 --seed 100 --out results/part2/search --configs pool pool-glove50 pool-glove100 pool-max pool-linear pool-nodropout pool-lr3e-3 pool-trainable pool-random pool-data25 pool-data50 lstm lstm-bi lstm-h64 lstm-h256 lstm-nodropout lstm-trainable lstm-random lstm-data25 lstm-data50
python -m part2.cv --folds 5 --runs 1 --seed 100 --out results/part2/search2 --configs pool-fasttext300 lstm-fasttext300 pool-trainable-nodropout pool-trainable-fasttext300 lstm-bi-h256 lstm-bi-fasttext300
python -m part2.cv --configs pool pool-trainable lstm lstm-bi-fasttext300 --out results/part2/final
python -m part2.analyze
python -m part2.errors
```

| file | |
|---|---|
| `part2/embeddings.py` | tokeniser, loading vectors, mapping texts to ids |
| `part2/explore.py` | coverage, neighbours, similarities, zero-shot check, analogies |
| `part2/models.py` | embed-and-pool / LSTM classifier and training with early stopping |
| `part2/cv.py` | all configurations and the cross-validation runner |
| `part2/analyze.py` | search and final comparisons, figures |
| `part2/errors.py` | features and Bayesian correctness model |
| `slides_part2.html` | backup slides (`slides_part2.pdf`) |

# NLP1 Project 3: LLM classifiers on ISEAR

Model: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), compared on the dev split with
SmolLM2-360M-Instruct, Qwen3-0.6B and Qwen2.5-1.5B-Instruct (Llama-3.2-3B is gated).
Framing: the model answers with the emotion word; each of the 7 words is scored by its first token, so every text gets a label and a distribution.
Prompting: 4 instructions × 2 answer formats × generation/scoring/contextual calibration; few-shot number, order and choice
(random draws and nearest neighbours by [BGE](https://huggingface.co/BAAI/bge-large-en-v1.5) embeddings); temperature and top-p.
Fine-tuning: LoRA (peft) with cross-entropy on the answer token; one-factor-at-a-time search on the dev split, and the cheapest
setting within 1 point of the best is kept. Also: a linear probe on frozen Qwen hidden states.
Evaluation: the 10 folds of repeat 0 from Projects 1 and 2 (same folds, paired), Bayesian correlated t-test with a ROPE of 1 point.
Robustness (models trained on fold 0): emotion words masked as "...", back-translation through German
([opus-mt](https://huggingface.co/Helsinki-NLP/opus-mt-en-de)), rewriting by Qwen2.5-3B-Instruct,
[enISEAR](https://www.romanklinger.de/data-sets/) (Troiano et al., 2019) and [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions)
(Demszky et al., 2020) mapped to the ISEAR labels. Extra mile: selective prediction (risk–coverage) and calibration.

The GPU parts ran on Snellius (one A100 per job, `part3/job.sh`); the Project 1/2 baselines and the analysis ran on a laptop.

## Reproduce

```bash
pip install -r requirements.txt
mkdir -p logs
sbatch -J p3-prompting part3/job.sh "part3.prompting few" "part3.prompting sampling" "part3.prompting models" "part3.prompting zero"
sbatch -J p3-finetune part3/job.sh "part3.finetune"
sbatch -J p3-paraphrase part3/job.sh "part3.paraphrase"
sbatch -J p3-final --dependency=afterok:<the three job ids> part3/job.sh \
  "part3.cv zero-shot few-shot few-shot-nearest probe lora" "part3.robustness zero-shot few-shot few-shot-nearest lora probe"
python -m part3.robustness tfidf-loglin bilstm
python -m part3.analyze
```

| file | |
|---|---|
| `part3/llm.py` | model loading, prompts, scoring of the answer options, generation, hidden-state features |
| `part3/splits.py` | folds, dev split, few-shot example selection |
| `part3/prompting.py` | 0-shot, few-shot, sampling and other-model experiments on the dev split |
| `part3/finetune.py` | LoRA training loop, hyperparameter search, LoRA vs full fine-tuning resources |
| `part3/cv.py` | final 10-fold runs of every LLM system |
| `part3/testsets.py` | enISEAR, GoEmotions and emotion-word masking |
| `part3/paraphrase.py` | back-translation and LLM paraphrases with quality measures |
| `part3/robustness.py` | every system on every stress test |
| `part3/analyze.py` | tables, Bayesian comparisons and figures |
| `part3/job.sh` | Snellius job script |
| `slides_part3.html` | backup slides (`slides_part3.pdf`) |
