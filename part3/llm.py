import re

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from data import LABELS

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
}
ENCODER = "BAAI/bge-large-en-v1.5"
LETTERS = "ABCDEFG"
DEFINITIONS = {
    "joy": "something good happened that you wanted",
    "fear": "you expected danger or harm",
    "anger": "someone treated you unfairly or got in your way",
    "sadness": "you lost someone or something that mattered",
    "disgust": "something or someone repelled you",
    "shame": "others saw you fail or behave badly",
    "guilt": "you did something wrong that you regret",
}
TASK = "The text describes a situation in which the writer felt one strong emotion. Which emotion did the writer feel?"
INSTRUCTIONS = {
    "minimal": "Classify the emotion of the text.",
    "task": TASK,
    "definitions": TASK + "\n" + "\n".join(f"{e.capitalize()}: {d}." for e, d in DEFINITIONS.items()),
    "expert": "You are a psychologist who studies emotions. " + TASK,
}
OPTIONS = {
    "letter": "Options:\n" + "\n".join(f"{l}. {e}" for l, e in zip(LETTERS, LABELS)) + "\nAnswer with the letter only.",
    "word": "Options: " + ", ".join(LABELS) + ".\nAnswer with the emotion only.",
}
STEMS = {"joy": 0, "fear": 1, "ang": 2, "sad": 3, "disgust": 4, "sham": 5, "asham": 5, "guilt": 6}


def answer(label, framing):
    return LETTERS[label] if framing == "letter" else LABELS[label]


def messages(text, instruction, framing, demos=()):
    chat = [{"role": "system", "content": INSTRUCTIONS[instruction] + "\n" + OPTIONS[framing]}]
    for t, y in demos:
        chat += [{"role": "user", "content": f"Text: {t}"}, {"role": "assistant", "content": answer(y, framing)}]
    return chat + [{"role": "user", "content": f"Text: {text}"}]


def parse(output, framing):
    if framing == "letter":
        m = re.search(r"\b([A-G])\b", output)
        return LETTERS.index(m.group(1)) if m else -1
    m = re.search(r"\b(" + "|".join(STEMS) + ")", output.lower())
    return STEMS[m.group(1)] if m else -1


def softmax(logp):
    p = np.exp(logp - logp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def nucleus(logits, temperature, top_p):
    probs = (logits / temperature).softmax(-1)
    if top_p >= 1:
        return probs
    sorted_p, order = probs.sort(-1, descending=True)
    sorted_p[sorted_p.cumsum(-1) - sorted_p > top_p] = 0
    probs = torch.zeros_like(probs).scatter(-1, order, sorted_p)
    return probs / probs.sum(-1, keepdim=True)


def reset_memory():
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()


def memory():
    if DEVICE == "mps":
        return torch.mps.current_allocated_memory()
    if DEVICE == "cuda":
        return torch.cuda.max_memory_allocated()
    return 0


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()


class LM:
    def __init__(self, name, adapter=None, dtype=torch.bfloat16):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(MODELS[name])
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=dtype).to(DEVICE)
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.options = {"letter": [self.variants(l) for l in LETTERS], "word": self.first_tokens()}
        self.targets = {f: [self.tok.encode(answer(c, f), add_special_tokens=False)[0] for c in range(7)]
                        for f in ("letter", "word")}

    def variants(self, s):
        ids = [self.tok.encode(v, add_special_tokens=False) for v in (s, " " + s)]
        return sorted({i[0] for i in ids if len(i) == 1})

    def first_tokens(self):
        firsts = [{self.tok.encode(v, add_special_tokens=False)[0] for v in (e, e.capitalize())} for e in LABELS]
        shared = {t for i, a in enumerate(firsts) for j, b in enumerate(firsts) if i != j for t in a & b}
        return [sorted(f - shared) for f in firsts]

    def prompt(self, chat):
        return self.tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)

    def encode(self, prompts):
        return self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)

    def last_logits(self, prompts, batch_size=32):
        for s in range(0, len(prompts), batch_size):
            with torch.inference_mode():
                out = self.model(**self.encode(prompts[s:s + batch_size]), logits_to_keep=1, use_cache=False)
            yield out.logits[:, -1].float()

    def option_scores(self, prompts, framing, batch_size=32):
        out = []
        for logits in self.last_logits(prompts, batch_size):
            logp = logits.log_softmax(-1)
            out.append(torch.stack([logp[:, ids].logsumexp(-1) for ids in self.options[framing]], 1).cpu())
        return torch.cat(out).numpy()

    def sampling_probs(self, prompts, framing, settings, batch_size=32):
        out = {s: [] for s in settings}
        for logits in self.last_logits(prompts, batch_size):
            for t, p in settings:
                probs = nucleus(logits, t, p)
                out[(t, p)].append(torch.stack([probs[:, ids].sum(-1) for ids in self.options[framing]], 1).cpu())
        return {s: torch.cat(v).numpy() for s, v in out.items()}

    def word_scores(self, prompts, batch_size=32):
        words = [self.tok.encode(v, add_special_tokens=False) for e in LABELS for v in (e, e.capitalize())]
        keep = max(map(len, words)) + 1
        prompt_ids = [self.tok.encode(p, add_special_tokens=False) for p in prompts]
        rows = [(i, j) for i in range(len(prompts)) for j in range(len(words))]
        scores = np.zeros((len(prompts), len(words)))
        for s in range(0, len(rows), batch_size):
            batch = rows[s:s + batch_size]
            seqs = [prompt_ids[i] + words[j] for i, j in batch]
            width = max(map(len, seqs))
            ids = torch.full((len(batch), width), self.tok.pad_token_id)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for k, q in enumerate(seqs):
                ids[k, width - len(q):] = torch.tensor(q)
                mask[k, width - len(q):] = 1
            with torch.inference_mode():
                out = self.model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE), logits_to_keep=keep, use_cache=False)
            logp = out.logits.float().log_softmax(-1).cpu().numpy()
            for k, (i, j) in enumerate(batch):
                w = words[j]
                scores[i, j] = sum(logp[k, p, t] for p, t in zip(range(keep - 1 - len(w), keep - 1), w))
        return np.logaddexp(scores[:, 0::2], scores[:, 1::2])

    def generate(self, prompts, batch_size=32, max_new_tokens=8):
        out = []
        for s in range(0, len(prompts), batch_size):
            enc = self.encode(prompts[s:s + batch_size])
            with torch.inference_mode():
                g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, top_p=None, top_k=None,
                                        temperature=None, pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out

    def embed(self, texts, layers, batch_size=32):
        out = []
        for s in range(0, len(texts), batch_size):
            enc = self.encode(texts[s:s + batch_size])
            with torch.inference_mode():
                h = self.model(**enc, output_hidden_states=True, logits_to_keep=1, use_cache=False).hidden_states
            m = enc["attention_mask"].unsqueeze(-1)
            out.append(torch.stack([(h[l] * m).sum(1) / m.sum(1) for l in layers], 1).float().cpu())
        return torch.cat(out).numpy()


def sentence_embeddings(texts, batch_size=64):
    tok = AutoTokenizer.from_pretrained(ENCODER)
    model = AutoModel.from_pretrained(ENCODER).to(DEVICE).eval()
    out = []
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            h = model(**enc).last_hidden_state[:, 0]
        out.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu())
    return torch.cat(out).numpy()
