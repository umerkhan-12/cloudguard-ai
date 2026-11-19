"""Fine-tune a code encoder (CodeBERT by default) - run this on a GPU (Colab).

    python -m cloudguard.train_encoder --task iam
    python -m cloudguard.train_encoder --task terraform --max-train 20000

One multi-task head: output 0 = "is it misconfigured / does it violate
anything", the remaining outputs = which vulnerability tags / which rule IDs.
A plain PyTorch loop is used (no Trainer) so it behaves the same across
transformers versions.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from . import config as C
from . import iam_data as D
from . import tf_data, tf_rules
from .metrics import best_threshold, binary_metrics
from .report import iam_result, tf_result


def _batches(n: int, bs: int, shuffle: bool, rng: np.random.Generator):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


class EncoderRunner:
    """Tokenise once, then train / predict with dynamic padding."""

    def __init__(self, model_name: str, n_labels: int, max_len: int):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.amp = self.device == "cuda"
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=n_labels, problem_type="multi_label_classification",
            ignore_mismatched_sizes=True)
        self.model.to(self.device)

    def encode(self, texts: list[str]) -> list[list[int]]:
        out = []
        for i in range(0, len(texts), 512):
            enc = self.tok(texts[i:i + 512], truncation=True, max_length=self.max_len)
            out += enc["input_ids"]
        return out

    def _collate(self, ids: list[list[int]]):
        torch = self.torch
        width = max(len(x) for x in ids)
        pad = self.tok.pad_token_id or 0
        input_ids = torch.full((len(ids), width), pad, dtype=torch.long)
        mask = torch.zeros((len(ids), width), dtype=torch.long)
        for r, x in enumerate(ids):
            input_ids[r, :len(x)] = torch.tensor(x)
            mask[r, :len(x)] = 1
        return input_ids.to(self.device), mask.to(self.device)

    def predict(self, ids: list[list[int]], bs: int = 64) -> np.ndarray:
        torch = self.torch
        self.model.eval()
        order = np.argsort([len(x) for x in ids])          # similar lengths together = fast
        out = np.zeros((len(ids), self.model.config.num_labels), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(ids), bs):
                sel = order[i:i + bs]
                x, m = self._collate([ids[j] for j in sel])
                with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.amp):
                    logits = self.model(input_ids=x, attention_mask=m).logits
                out[sel] = torch.sigmoid(logits.float()).cpu().numpy()
        return out

    def fit(self, tr_ids, Y_tr, va_ids, Y_va, epochs: int, lr: float, bs: int,
            seed: int = C.SEED) -> list[dict]:
        torch = self.torch
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        Yt = torch.tensor(Y_tr, dtype=torch.float32)
        pos = Yt.sum(0)
        pos_weight = ((len(Yt) - pos) / pos.clamp(min=1)).clamp(1.0, 20.0).to(self.device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * math.ceil(len(tr_ids) / bs)
        warm = max(1, int(0.1 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        scaler = torch.amp.GradScaler(self.device, enabled=self.amp)

        history, best, best_state, step = [], -1.0, None, 0
        for ep in range(1, epochs + 1):
            self.model.train()
            t0, running, n_b = time.time(), 0.0, 0
            for sel in _batches(len(tr_ids), bs, True, rng):
                x, m = self._collate([tr_ids[j] for j in sel])
                y = Yt[sel].to(self.device)
                with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.amp):
                    logits = self.model(input_ids=x, attention_mask=m).logits
                loss = loss_fn(logits.float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                running += loss.item()
                n_b += 1
                step += 1
                if step % 100 == 0:
                    print(f"    step {step}/{steps}  loss {running / n_b:.4f}", flush=True)
            pv = self.predict(va_ids)
            val = binary_metrics(Y_va[:, 0], pv[:, 0] >= 0.5, pv[:, 0], n_boot=1)
            history.append({"epoch": ep, "train_loss": running / max(1, n_b),
                            "val_macro_f1": val["macro_f1"], "val_pr_auc": val.get("pr_auc"),
                            "seconds": round(time.time() - t0, 1)})
            print(f"  epoch {ep}/{epochs}  loss {running / max(1, n_b):.4f}  "
                  f"val macro-F1 {val['macro_f1']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            score = val.get("pr_auc") or val["macro_f1"]
            if score > best:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history

    def save(self, folder, labels: list[str], thresholds: np.ndarray, extra: dict) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(folder)
        self.tok.save_pretrained(folder)
        (folder / "cloudguard.json").write_text(json.dumps(
            {"labels": labels, "thresholds": [float(t) for t in thresholds],
             "max_len": self.max_len, **extra}))


def _thresholds(Y_va: np.ndarray, pv: np.ndarray) -> np.ndarray:
    return np.array([best_threshold(Y_va[:, j], pv[:, j]) for j in range(Y_va.shape[1])])


def run_iam(model_name: str, epochs: int, lr: float, bs: int, max_len: int, tag: str) -> dict:
    C.ensure_dirs()
    sp = D.load_splits()
    train, val, test, ood = sp["train"], sp["val"], sp["test"], D.load_ood()
    print(f"== IAM / {model_name} ==  train {len(train)} val {len(val)} test {len(test)}")
    run = EncoderRunner(model_name, len(C.IAM_LABELS), max_len)
    enc = {k: run.encode([D.record_text(r) for r in v])
           for k, v in (("train", train), ("val", val), ("test", test), ("ood", ood))}
    Y_tr, Y_va = D.label_matrix(train), D.label_matrix(val)
    t0 = time.time()
    history = run.fit(enc["train"], Y_tr, enc["val"], Y_va, epochs, lr, bs)
    thr = _thresholds(Y_va, run.predict(enc["val"]))
    pt, po = run.predict(enc["test"]), run.predict(enc["ood"])
    meta = {"model": model_name, "epochs": epochs, "lr": lr, "batch_size": bs, "max_len": max_len,
            "device": run.device, "train_seconds": round(time.time() - t0, 1), "history": history}
    run.save(C.ARTIFACTS / "iam" / tag, C.IAM_LABELS, thr, {"model": model_name})
    return iam_result(f"iam_{tag}", f"Fine-tuned {model_name.split('/')[-1]}", "neural", test, ood,
                      (pt[:, 0] >= thr[0]).astype(int), pt[:, 0], (pt[:, 1:] >= thr[1:]).astype(int),
                      (po[:, 0] >= thr[0]).astype(int), po[:, 0], pt[:, 1:], meta)


def run_terraform(model_name: str, epochs: int, lr: float, bs: int, max_len: int, tag: str,
                  max_train: int | None) -> dict:
    C.ensure_dirs()
    task = tf_data.load_task(max_train)
    train, val, test, rules, labels = (task[k] for k in ("train", "val", "test", "rules", "labels"))
    if len(val) > 3000:
        val = val.sample(3000, random_state=C.SEED).reset_index(drop=True)
    print(f"== Terraform / {model_name} ==  train {len(train)} val {len(val)} test {len(test)} "
          f"labels {len(labels)}\n  training data: {task['train_source']}")
    run = EncoderRunner(model_name, len(labels), max_len)
    enc = {k: run.encode(v["tf_code"].tolist()) for k, v in (("train", train), ("val", val),
                                                              ("test", test))}
    truncated = float(np.mean([len(x) >= max_len for x in enc["test"]]))
    Y_tr, Y_va, Y_te = (tf_data.label_matrix(d, rules) for d in (train, val, test))
    t0 = time.time()
    history = run.fit(enc["train"], Y_tr, enc["val"], Y_va, epochs, lr, bs)
    thr = _thresholds(Y_va, run.predict(enc["val"]))
    pt = run.predict(enc["test"])
    common = [r for r in rules if r in tf_rules.IMPLEMENTED]
    meta = {"model": model_name, "epochs": epochs, "lr": lr, "batch_size": bs, "max_len": max_len,
            "device": run.device, "train_seconds": round(time.time() - t0, 1), "history": history,
            "train_source": task["train_source"], "n_train": len(train),
            "test_files_truncated": truncated}
    run.save(C.ARTIFACTS / "terraform" / tag, labels, thr, {"model": model_name})
    return tf_result(f"tf_{tag}", f"Fine-tuned {model_name.split('/')[-1]}", "neural", Y_te,
                     (pt >= thr).astype(int), pt, rules, common, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["iam", "terraform"], required=True)
    ap.add_argument("--model", default="microsoft/codebert-base")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=20_000, help="Terraform training rows")
    ap.add_argument("--tag", default="codebert", help="name of the artifact/result")
    a = ap.parse_args()
    if a.task == "iam":
        run_iam(a.model, a.epochs or 8, a.lr or 3e-5, a.batch_size, a.max_len or 384, a.tag)
    else:
        run_terraform(a.model, a.epochs or 3, a.lr or 3e-5, a.batch_size, a.max_len or 512, a.tag,
                      a.max_train)


if __name__ == "__main__":
    main()
