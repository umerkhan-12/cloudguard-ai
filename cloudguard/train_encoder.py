"""Fine-tune a code encoder (CodeBERT by default) - run this on a GPU (Colab).

    python -m cloudguard.train_encoder --task iam --seeds 0 1 2
    python -m cloudguard.train_encoder --task iam --dataset real --seeds 0 1 2
    python -m cloudguard.train_encoder --task terraform --windows 4 --max-train 20000

One multi-task head: output 0 = "is it misconfigured / does it violate anything",
the remaining outputs = which vulnerability tags / which rule IDs.

Upgrades over the first version:
* ``--seeds``        several runs; results are aggregated (mean, std).
* ``--windows N``    long Terraform files are cut into overlapping 512-token windows;
                     a file's score is the max over its windows (multiple-instance
                     learning), so nothing is silently truncated.
* ``--rare-boost K`` IAM examples with a rare flaw are repeated up to K times.
* ``--dataset real`` train on the real IAM policies instead of the synthetic ones.

A plain PyTorch loop is used (no Trainer) so it behaves the same across versions.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from . import config as C
from . import iam_data as D
from . import seeds as S
from . import tf_data, tf_rules
from .metrics import best_threshold, binary_metrics, save_result
from .report import iam_result, tf_result
from .specs import SPECS, IamSpec


def boost_indices(Y_tags: np.ndarray, factor: int, rare_below: float = 0.10) -> np.ndarray:
    """Training row indices with rows that carry a rare tag repeated (up to ``factor`` times)."""
    n = len(Y_tags)
    if factor <= 1 or Y_tags.shape[1] == 0:
        return np.arange(n)
    prevalence = Y_tags.mean(0)
    idx = []
    for i in range(n):
        tags = np.flatnonzero(Y_tags[i])
        rarest = prevalence[tags].min() if len(tags) else 1.0
        copies = factor if rarest < rare_below else (max(1, factor // 2) if rarest < 2 * rare_below else 1)
        idx += [i] * copies
    return np.asarray(idx)


class EncoderRunner:
    """Tokenise once (optionally into windows), then train / predict with dynamic padding."""

    def __init__(self, model_name: str, n_labels: int, max_len: int, seed: int = C.SEED,
                 stride: int = 128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.manual_seed(seed)                       # also fixes the new classifier head
        self.torch = torch
        self.seed = seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.amp = self.device == "cuda"
        self.max_len, self.stride = max_len, min(stride, max_len // 4)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=n_labels, problem_type="multi_label_classification",
            ignore_mismatched_sizes=True)
        self.model.to(self.device)

    # ---- tokenisation -> a list of windows per file --------------------------------
    def encode(self, texts: list[str], max_windows: int = 1) -> list[list[list[int]]]:
        files: list[list[list[int]]] = []
        for i in range(0, len(texts), 256):
            batch = texts[i:i + 256]
            if max_windows <= 1:
                enc = self.tok(batch, truncation=True, max_length=self.max_len)
                files += [[ids] for ids in enc["input_ids"]]
                continue
            enc = self.tok(batch, truncation=True, max_length=self.max_len, stride=self.stride,
                           return_overflowing_tokens=True)
            groups: list[list[list[int]]] = [[] for _ in batch]
            for ids, src in zip(enc["input_ids"], enc["overflow_to_sample_mapping"]):
                groups[src].append(ids)
            for g in groups:
                if len(g) > max_windows:                  # keep windows spread over the whole file
                    keep = np.unique(np.linspace(0, len(g) - 1, max_windows).round().astype(int))
                    g = [g[j] for j in keep]
                files.append(g)
        return files

    def _collate(self, seqs: list[list[int]]):
        torch = self.torch
        width = max(len(x) for x in seqs)
        pad = self.tok.pad_token_id or 0
        input_ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for r, x in enumerate(seqs):
            input_ids[r, :len(x)] = torch.tensor(x)
            mask[r, :len(x)] = 1
        return input_ids.to(self.device), mask.to(self.device)

    def _file_logits(self, files: list[list[list[int]]]):
        """Logits per file = max over that file's windows."""
        torch = self.torch
        seqs, spans = [], []
        for f in files:
            spans.append((len(seqs), len(seqs) + len(f)))
            seqs += f
        x, m = self._collate(seqs)
        with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.amp):
            logits = self.model(input_ids=x, attention_mask=m).logits
        logits = logits.float()
        if all(b - a == 1 for a, b in spans):
            return logits
        return torch.stack([logits[a:b].max(0).values for a, b in spans])

    def predict(self, files: list[list[list[int]]], max_seqs: int = 48) -> np.ndarray:
        torch = self.torch
        self.model.eval()
        order = np.argsort([sum(len(w) for w in f) for f in files])     # similar sizes together
        out = np.zeros((len(files), self.model.config.num_labels), dtype=np.float32)
        i = 0
        with torch.no_grad():
            while i < len(order):
                chunk, n_seq = [], 0
                while i < len(order) and (not chunk or n_seq + len(files[order[i]]) <= max_seqs):
                    chunk.append(order[i])
                    n_seq += len(files[order[i]])
                    i += 1
                out[chunk] = torch.sigmoid(self._file_logits([files[j] for j in chunk])).cpu().numpy()
        return out

    def fit(self, tr_files, Y_tr, va_files, Y_va, epochs: int, lr: float, bs: int,
            row_index: np.ndarray | None = None, max_seqs: int = 16) -> list[dict]:
        """``bs`` files per optimiser step; each step is split into micro-batches of at most
        ``max_seqs`` windows so GPU memory does not grow with the number of windows per file."""
        torch = self.torch
        rng = np.random.default_rng(self.seed)
        rows = np.arange(len(tr_files)) if row_index is None else np.asarray(row_index)
        Yt = torch.tensor(Y_tr, dtype=torch.float32)
        pos = Yt[rows].sum(0)
        pos_weight = ((len(rows) - pos) / pos.clamp(min=1)).clamp(1.0, 20.0).to(self.device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * math.ceil(len(rows) / bs)
        warm = max(1, int(0.1 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        scaler = torch.amp.GradScaler(self.device, enabled=self.amp)

        history, best, best_state, step = [], -1.0, None, 0
        for ep in range(1, epochs + 1):
            self.model.train()
            t0, running, n_b = time.time(), 0.0, 0
            perm = rows[rng.permutation(len(rows))]
            for i in range(0, len(perm), bs):
                sel = perm[i:i + bs]
                micro, cur, n_seq = [], [], 0
                for j in sel:
                    w = len(tr_files[j])
                    if cur and n_seq + w > max_seqs:
                        micro.append(cur)
                        cur, n_seq = [], 0
                    cur.append(j)
                    n_seq += w
                micro.append(cur)
                opt.zero_grad(set_to_none=True)
                loss_total = 0.0
                for mb in micro:
                    logits = self._file_logits([tr_files[j] for j in mb])
                    mb_loss = loss_fn(logits, Yt[mb].to(self.device)) * (len(mb) / len(sel))
                    scaler.scale(mb_loss).backward()
                    loss_total += mb_loss.item()
                loss = torch.tensor(loss_total)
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
            pv = self.predict(va_files)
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


def _thin(rows, n: int):
    """About ``n`` rows spread evenly over the list (keeps both classes in a smoke test)."""
    return rows[::max(1, len(rows) // n)][:n]


def run_iam(spec: IamSpec, model_name: str, epochs: int, lr: float, bs: int, max_len: int,
            tag: str, seed: int, rare_boost: int, save_model: bool, limit: int | None = None) -> dict:
    C.ensure_dirs()
    data = spec.load()
    train, val, test, ood = data["train"], data["val"], data["test"], data["ood"]
    if limit:
        train, val, test, ood = (_thin(v, limit) for v in (train, val, test, ood))
    key = f"{spec.prefix}_{tag}"
    print(f"== {spec.name} / {model_name} / seed {seed} ==  train {len(train)} val {len(val)} "
          f"test {len(test)} challenge {len(ood)}")
    run = EncoderRunner(model_name, len(spec.labels), max_len, seed)
    enc = {k: run.encode([D.record_text(r) for r in v])
           for k, v in (("train", train), ("val", val), ("test", test), ("ood", ood))}
    Y_tr, Y_va = D.label_matrix(train, spec.tags), D.label_matrix(val, spec.tags)
    rows = boost_indices(Y_tr[:, 1:], rare_boost)
    if rare_boost > 1:
        print(f"  rare-flaw boost x{rare_boost}: {len(train)} -> {len(rows)} training rows")
    t0 = time.time()
    history = run.fit(enc["train"], Y_tr, enc["val"], Y_va, epochs, lr, bs, rows)
    thr = _thresholds(Y_va, run.predict(enc["val"]))
    pt = run.predict(enc["test"])
    po = run.predict(enc["ood"]) if len(ood) else None
    meta = {"model": model_name, "epochs": epochs, "lr": lr, "batch_size": bs, "max_len": max_len,
            "device": run.device, "train_seconds": round(time.time() - t0, 1), "history": history,
            "seed": seed, "rare_boost": rare_boost, "n_train": len(train)}
    if save_model:
        run.save(C.ARTIFACTS / spec.folder / tag, spec.labels, thr, {"model": model_name})
    tags_te = (pt[:, 1:] >= thr[1:]).astype(int) if spec.tags else np.zeros((len(test), 0), int)
    res = iam_result(key, f"Fine-tuned {model_name.split('/')[-1]}"
                          + (" + rare-flaw boost" if rare_boost > 1 else ""), "neural", test, ood,
                     (pt[:, 0] >= thr[0]).astype(int), pt[:, 0], tags_te,
                     None if po is None else (po[:, 0] >= thr[0]).astype(int),
                     None if po is None else po[:, 0], pt[:, 1:] if spec.tags else None, meta,
                     spec=spec, save=False)
    save_result(S.seed_path(key, seed), res)
    return res


def run_terraform(model_name: str, epochs: int, lr: float, bs: int, max_len: int, tag: str,
                  max_train: int | None, windows: int, seed: int, save_model: bool,
                  limit: int | None = None) -> dict:
    C.ensure_dirs()
    task = tf_data.load_task(max_train)
    train, val, test, rules, labels = (task[k] for k in ("train", "val", "test", "rules", "labels"))
    if limit:                       # smoke test on the LONGEST files = the worst case for GPU memory
        train = train.assign(n=train["tf_code"].str.len()).nlargest(limit, "n").drop(columns="n")
        train = train.reset_index(drop=True)
        val, test = val.head(limit).reset_index(drop=True), test.head(limit).reset_index(drop=True)
    if len(val) > 3000:
        val = val.sample(3000, random_state=C.SEED).reset_index(drop=True)
    print(f"== Terraform / {model_name} / seed {seed} / {windows} window(s) ==  train {len(train)} "
          f"val {len(val)} test {len(test)} labels {len(labels)}\n  data: {task['train_source']}")
    run = EncoderRunner(model_name, len(labels), max_len, seed)
    eval_windows = max(windows * 2, 1) if windows > 1 else 1
    enc = {"train": run.encode(train["tf_code"].tolist(), windows),
           "val": run.encode(val["tf_code"].tolist(), eval_windows),
           "test": run.encode(test["tf_code"].tolist(), eval_windows)}
    truncated = float(np.mean([len(f) >= (eval_windows if windows > 1 else 1) and len(f[-1]) >= max_len
                               for f in enc["test"]]))
    print(f"  windows per test file: mean {np.mean([len(f) for f in enc['test']]):.2f}, "
          f"files still cut off: {truncated:.1%}")
    Y_tr, Y_va, Y_te = (tf_data.label_matrix(d, rules) for d in (train, val, test))
    t0 = time.time()
    history = run.fit(enc["train"], Y_tr, enc["val"], Y_va, epochs, lr, bs)
    thr = _thresholds(Y_va, run.predict(enc["val"]))
    pt = run.predict(enc["test"])
    common = [r for r in rules if r in tf_rules.IMPLEMENTED]
    meta = {"model": model_name, "epochs": epochs, "lr": lr, "batch_size": bs, "max_len": max_len,
            "windows": windows, "device": run.device, "train_seconds": round(time.time() - t0, 1),
            "history": history, "train_source": task["train_source"], "n_train": len(train),
            "test_files_truncated": truncated, "seed": seed}
    if save_model:
        run.save(C.ARTIFACTS / "terraform" / tag, labels, thr, {"model": model_name})
    key = f"tf_{tag}"
    res = tf_result(key, f"Fine-tuned {model_name.split('/')[-1]}"
                         + (f" ({windows} windows)" if windows > 1 else ""), "neural", Y_te,
                    (pt >= thr).astype(int), pt, rules, common, meta, save=False)
    save_result(S.seed_path(key, seed), res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["iam", "terraform"], required=True)
    ap.add_argument("--dataset", choices=list(SPECS), default="synthetic", help="IAM only")
    ap.add_argument("--model", default="microsoft/codebert-base")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=20_000, help="Terraform training rows")
    ap.add_argument("--windows", type=int, default=1, help="Terraform: windows per file")
    ap.add_argument("--rare-boost", type=int, default=1, help="IAM: repeat rare-flaw rows K times")
    ap.add_argument("--seeds", type=int, nargs="+", default=[C.SEED])
    ap.add_argument("--tag", default="codebert", help="name of the result/artifact")
    ap.add_argument("--save-model", action="store_true", help="also save the weights (450 MB)")
    ap.add_argument("--force", action="store_true", help="redo seeds that already have a result")
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke test on ~N rows; results get a smoke_ prefix")
    a = ap.parse_args()
    tag = f"smoke_{a.tag}" if a.limit else a.tag
    key = (f"{SPECS[a.dataset].prefix}_{tag}" if a.task == "iam" else f"tf_{tag}")
    for seed in a.seeds:
        if S.seed_path(key, seed).exists() and not a.force:
            print(f"-- seed {seed}: already done, skipping (use --force to redo)")
            continue
        if a.task == "iam":
            spec = SPECS[a.dataset]
            run_iam(spec, a.model, a.epochs or 8, a.lr or 3e-5, a.batch_size,
                    a.max_len or (512 if a.dataset == "real" else 384),
                    tag, seed, a.rare_boost, a.save_model and seed == a.seeds[0], a.limit)
        else:
            run_terraform(a.model, a.epochs or 3, a.lr or 3e-5, a.batch_size, a.max_len or 512,
                          tag, a.max_train, a.windows, seed, a.save_model and seed == a.seeds[0],
                          a.limit)
    res = S.aggregate(key)
    if res:
        b = res["binary"]["test"]
        print(f"== {key}: macro-F1 {b['macro_f1']:.3f} +/- {b.get('macro_f1_std', 0):.3f} "
              f"over {res['meta']['n_seeds']} seed(s)")


if __name__ == "__main__":
    main()
