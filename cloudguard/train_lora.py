"""LoRA fine-tuning of a small instruction LLM as an IAM policy auditor (GPU / Colab).

    python -m cloudguard.train_lora                       # Qwen2.5-Coder-1.5B-Instruct
    python -m cloudguard.train_lora --model Qwen/Qwen2.5-Coder-0.5B-Instruct

The model reads a policy and *generates* its audit as JSON:

    {"verdict": "misconfigured", "vulnerabilities": ["wildcard_action", ...]}

The same test policies are scored twice - with the untouched base model
(zero-shot) and after LoRA fine-tuning - so the effect of fine-tuning is
measured directly.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time

import numpy as np

from . import config as C
from . import iam_data as D
from .report import iam_result

SYSTEM = ("You are a cloud security auditor. You review AWS IAM policies and report "
          "misconfigurations. Answer with JSON only.")
INSTRUCTION = (
    "Audit this AWS IAM policy.\n"
    "Allowed vulnerability tags: " + ", ".join(C.IAM_VULNS) + ".\n"
    'Reply with JSON exactly in this form: {"verdict": "compliant" or "misconfigured", '
    '"vulnerabilities": [tags that apply, empty if compliant]}\n\n')


def user_prompt(rec: dict) -> str:
    return INSTRUCTION + D.record_text(rec)


def target(rec: dict) -> str:
    return json.dumps({"verdict": "misconfigured" if rec["label"] else "compliant",
                       "vulnerabilities": [v for v in C.IAM_VULNS
                                           if v in (rec.get("vulnerabilities") or [])]})


def parse_answer(text: str) -> tuple[int, list[str]]:
    """Read the model's reply; tolerant of extra text around the JSON."""
    m = re.search(r"\{.*?\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            verdict = int(str(obj.get("verdict", "")).strip().lower().startswith("misconf"))
            tags = [t for t in obj.get("vulnerabilities") or [] if t in C.IAM_VULNS]
            return verdict, tags
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
    low = text.lower()
    verdict = int("misconfigured" in low and "compliant" not in low.split("misconfigured")[0][-30:])
    return verdict, [t for t in C.IAM_VULNS if t in low]


class LLMRunner:
    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.amp = self.device == "cuda"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.name = model_name

    def prompt(self, rec: dict) -> str:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(rec)}]
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return f"### System\n{SYSTEM}\n### User\n{user_prompt(rec)}\n### Assistant\n"

    def add_lora(self, r: int = 16, alpha: int = 32, dropout: float = 0.05) -> dict:
        from peft import LoraConfig, get_peft_model
        names = {n.split(".")[-1] for n, _ in self.model.named_modules()}
        wanted = [n for n in ("q_proj", "k_proj", "v_proj", "o_proj") if n in names]
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                         task_type="CAUSAL_LM", target_modules=wanted or "all-linear")
        self.model = get_peft_model(self.model, cfg)
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"  LoRA r={r}: training {trainable / 1e6:.2f}M of {total / 1e6:.0f}M parameters "
              f"({100 * trainable / total:.2f}%)")
        return {"lora_r": r, "lora_alpha": alpha, "target_modules": wanted or "all-linear",
                "trainable_params": trainable, "total_params": total}

    # ------------------------------------------------------------------ train
    def fit(self, records: list[dict], epochs: int, lr: float, bs: int, accum: int,
            max_len: int, seed: int = C.SEED) -> list[dict]:
        torch = self.torch
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        eos = self.tok.eos_token or ""
        examples = []
        for rec in records:
            p = self.tok(self.prompt(rec), add_special_tokens=False)["input_ids"]
            a = self.tok(target(rec) + eos, add_special_tokens=False)["input_ids"]
            ids = (p + a)[-max_len:] if len(p) + len(a) > max_len else p + a
            labels = ([-100] * len(p) + a)[-len(ids):]
            examples.append((ids, labels))

        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        n_batches = math.ceil(len(examples) / bs)
        steps = max(1, epochs * math.ceil(n_batches / accum))
        warm = max(1, int(0.05 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.05, (steps - s) / max(1, steps - warm)))
        scaler = torch.amp.GradScaler(self.device, enabled=self.amp)
        pad = self.tok.pad_token_id
        history = []
        for ep in range(1, epochs + 1):
            self.model.train()
            t0, running, seen = time.time(), 0.0, 0
            order = rng.permutation(len(examples))
            opt.zero_grad(set_to_none=True)
            for b in range(n_batches):
                chunk = [examples[i] for i in order[b * bs:(b + 1) * bs]]
                width = max(len(i) for i, _ in chunk)
                x = torch.full((len(chunk), width), pad, dtype=torch.long)
                y = torch.full((len(chunk), width), -100, dtype=torch.long)
                m = torch.zeros((len(chunk), width), dtype=torch.long)
                for r, (ids, lab) in enumerate(chunk):          # right padding for training
                    x[r, :len(ids)] = torch.tensor(ids)
                    y[r, :len(lab)] = torch.tensor(lab)
                    m[r, :len(ids)] = 1
                x, y, m = x.to(self.device), y.to(self.device), m.to(self.device)
                with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.amp):
                    loss = self.model(input_ids=x, attention_mask=m, labels=y).loss
                scaler.scale(loss / accum).backward()
                if (b + 1) % accum == 0 or b == n_batches - 1:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                running += loss.item()
                seen += 1
                if seen % 25 == 0:
                    print(f"    epoch {ep} batch {seen}/{n_batches}  loss {running / seen:.4f}",
                          flush=True)
            history.append({"epoch": ep, "train_loss": running / max(1, seen),
                            "seconds": round(time.time() - t0, 1)})
            print(f"  epoch {ep}/{epochs}  loss {running / max(1, seen):.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        return history

    # --------------------------------------------------------------- generate
    def generate(self, records: list[dict], bs: int = 8, max_new_tokens: int = 72) -> list[str]:
        torch = self.torch
        self.model.eval()
        self.tok.padding_side = "left"                          # decoder-only: pad on the left
        outs: list[str] = [""] * len(records)
        prompts = [self.prompt(r) for r in records]
        order = np.argsort([len(p) for p in prompts])
        with torch.no_grad():
            for i in range(0, len(prompts), bs):
                sel = order[i:i + bs]
                enc = self.tok([prompts[j] for j in sel], return_tensors="pt", padding=True,
                               add_special_tokens=False).to(self.device)
                with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.amp):
                    gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                              pad_token_id=self.tok.pad_token_id)
                new = gen[:, enc["input_ids"].shape[1]:]
                for j, text in zip(sel, self.tok.batch_decode(new, skip_special_tokens=True)):
                    outs[j] = text.strip()
        return outs


def _score(key: str, system: str, runner: LLMRunner, test, ood, meta: dict) -> dict:
    t0 = time.time()
    raw_te, raw_ood = runner.generate(test), runner.generate(ood)
    parsed_te = [parse_answer(t) for t in raw_te]
    parsed_ood = [parse_answer(t) for t in raw_ood]
    tags = np.array([[int(v in tg) for v in C.IAM_VULNS] for _, tg in parsed_te])
    valid_json = float(np.mean([bool(re.search(r'\{\s*"verdict"', t)) for t in raw_te]))
    examples = [{"profile_id": r["profile_id"], "truth": target(r), "generated": g}
                for r, g in list(zip(test, raw_te))[:12]]
    res = iam_result(key, system, "generative", test, ood, [v for v, _ in parsed_te], None, tags,
                     [v for v, _ in parsed_ood], None,
                     meta={**meta, "valid_json_rate": valid_json, "examples": examples,
                           "generation_seconds": round(time.time() - t0, 1)})
    b = res["binary"]["test"]
    print(f"  {system}: macro-F1 {b['macro_f1']:.3f}  P {b['precision']:.3f}  R {b['recall']:.3f}  "
          f"valid JSON {valid_json:.0%}")
    return res


def run(model_name: str, epochs: int, lr: float, bs: int, accum: int, max_len: int,
        limit: int | None = None, skip_zero_shot: bool = False) -> None:
    C.ensure_dirs()
    sp = D.load_splits()
    train, test, ood = sp["train"], sp["test"], D.load_ood()
    pre = ""
    if limit:                                  # tiny smoke test: never overwrites real results
        train, test, ood = train[:limit], test[:limit], ood[:limit]
        pre = "smoke_"
    short = model_name.split("/")[-1]
    print(f"== IAM / generative LoRA / {model_name} ==  train {len(train)} test {len(test)}")
    runner = LLMRunner(model_name)
    base = {"model": model_name, "device": runner.device}
    if not skip_zero_shot:
        _score(f"{pre}iam_llm_zeroshot", f"{short} zero-shot (no training)", runner, test, ood, base)
    import gc
    gc.collect()
    if runner.device == "cuda":                 # free generation buffers before training (T4 has 15 GB)
        runner.torch.cuda.empty_cache()
    info = runner.add_lora()
    t0 = time.time()
    history = runner.fit(train, epochs, lr, bs, accum, max_len)
    meta = {**base, **info, "epochs": epochs, "lr": lr, "batch_size": bs * accum,
            "train_seconds": round(time.time() - t0, 1), "history": history}
    out = C.ARTIFACTS / "iam" / f"{pre}llm_lora"
    out.mkdir(parents=True, exist_ok=True)
    runner.model.save_pretrained(out)
    runner.tok.save_pretrained(out)
    (out / "cloudguard.json").write_text(json.dumps({"base_model": model_name, "system": SYSTEM,
                                                     "instruction": INSTRUCTION}))
    _score(f"{pre}iam_llm_lora", f"{short} + LoRA fine-tuning", runner, test, ood, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    ap.add_argument("--max-len", type=int, default=900)
    ap.add_argument("--limit", type=int, default=None, help="use only N records (smoke test)")
    ap.add_argument("--skip-zero-shot", action="store_true")
    a = ap.parse_args()
    run(a.model, a.epochs, a.lr, a.batch_size, a.accum, a.max_len, a.limit, a.skip_zero_shot)


if __name__ == "__main__":
    main()
