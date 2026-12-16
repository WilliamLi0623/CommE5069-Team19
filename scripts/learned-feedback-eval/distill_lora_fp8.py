"""Pure-PyTorch LoRA SFT supporting BF16/FP8-dequantized Qwen3.5/3.8/Gemma4/Qwen4 models.

Extends distill_lora.py (frozen) for larger FP8 checkpoints:
  --dequantize-fp8   load FineGrainedFP8 weights dequantized to BF16 and strip
                     quantization_config from saved merged config.json.
  --device-map       "single" (default, .to("cuda")) or "auto" (multi-GPU / CPU offload).
  --save-adapter-only  write adapter_model.safetensors + adapter_config.json without merging.
  --trust-remote-code  pass trust_remote_code=True to AutoTokenizer / AutoConfig / AutoModel.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import shutil
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn


def load_conversations(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def split_by_goal(rows: List[Dict[str, Any]], val_frac: float, seed: int):
    goals = sorted({json.dumps(r.get("goal", r.get("seed", i))) for i, r in enumerate(rows)})
    rng = random.Random(seed)
    rng.shuffle(goals)
    n_val = int(round(len(goals) * val_frac)) if val_frac > 0 else 0
    val_goals = set(goals[:n_val])
    train = [r for i, r in enumerate(rows) if json.dumps(r.get("goal", r.get("seed", i))) not in val_goals]
    val = [r for i, r in enumerate(rows) if json.dumps(r.get("goal", r.get("seed", i))) in val_goals]
    return train, val


def render_turns(tok, messages: List[Dict[str, str]], tkw: Dict[str, Any]) -> List[Tuple[str, str]]:
    out = []
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prompt = tok.apply_chat_template(messages[:k], tokenize=False, add_generation_prompt=True, **tkw)
        full = tok.apply_chat_template(messages[:k + 1], tokenize=False, add_generation_prompt=False, **tkw)
        if not full.startswith(prompt):
            raise ValueError(
                "chat template mismatch: full does not start with generation prompt\n"
                f"PROMPT TAIL: {prompt[-160:]!r}\nFULL AROUND: {full[max(0, len(prompt)-40):len(prompt)+160]!r}"
            )
        target = full[len(prompt):]
        if m["content"] not in target:
            raise ValueError(f"chat template dropped/altered reply: {target[:200]!r}")
        out.append((prompt, target))
    return out


def encode(tok, rows: List[Dict[str, Any]], tkw: Dict[str, Any], max_len: int):
    examples, dropped = [], 0
    for r in rows:
        for prompt, target in render_turns(tok, r["messages"], tkw):
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            t = tok(target, add_special_tokens=False)["input_ids"]
            if len(p) + len(t) > max_len:
                dropped += 1
                continue
            examples.append({"input_ids": p + t, "labels": [-100] * len(p) + t,
                             "prompt": prompt, "target": target})
    return examples, dropped


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_out = self.base(x)
        dx = x.to(self.lora_A.dtype) @ self.lora_A.t() @ self.lora_B.t()
        return base_out + dx.to(base_out.dtype) * self.scale

    @torch.no_grad()
    def merge_and_unwrap(self) -> nn.Linear:
        delta = ((self.lora_B @ self.lora_A) * self.scale).to(self.base.weight.device, dtype=self.base.weight.dtype)
        self.base.weight.data += delta
        return self.base


def inject_lora(model: nn.Module, r: int, alpha: int,
                target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj")):
    replaced = 0
    for name, mod in list(model.named_modules()):
        if "vision" in name or "visual" in name or "audio" in name or "lm_head" in name or "embed" in name:
            continue
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in target_suffixes:
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], LoRALinear(mod, r=r, alpha=alpha))
            replaced += 1
    return replaced


def merge_lora(model: nn.Module):
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRALinear):
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], mod.merge_and_unwrap())


def collect_lora_state_and_modules(model: nn.Module) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    state = {}
    targets = set()
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            targets.add(name.split(".")[-1])
            state[f"base_model.model.{name}.lora_A.weight"] = mod.lora_A.detach().cpu()
            state[f"base_model.model.{name}.lora_B.weight"] = mod.lora_B.detach().cpu()
    return state, sorted(targets)


def input_device_of(model: nn.Module) -> torch.device:
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None:
        return emb.weight.device
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda")


def collate(batch, pad_id: int, device: torch.device):
    n = max(len(e["input_ids"]) for e in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, e in enumerate(batch):
        L = len(e["input_ids"])
        ids[i, :L] = torch.tensor(e["input_ids"])
        lab[i, :L] = torch.tensor(e["labels"])
        att[i, :L] = 1
    return ids.to(device), lab.to(device), att.to(device)


def token_loss(model, ids, lab, att):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=att).logits
    logits = logits[:, :-1].float()
    tgt = lab[:, 1:].to(logits.device)
    loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                       ignore_index=-100, reduction="sum")
    return loss, int((tgt != -100).sum())


@torch.no_grad()
def evaluate(model, examples, batch_size: int, pad_id: int, device: torch.device) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(examples), batch_size):
        b = examples[i:i + batch_size]
        ids, lab, att = collate(b, pad_id, device)
        loss, k = token_loss(model, ids, lab, att)
        tot += float(loss)
        n += k
    model.train()
    return tot / max(n, 1)


def resolve_local_snapshot(model_id: str) -> pathlib.Path | None:
    p = pathlib.Path(model_id)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    try:
        return pathlib.Path(snapshot_download(model_id, local_files_only=True))
    except Exception:
        return None


def copy_auxiliary_files(src_dir: pathlib.Path | None, dst_dir: pathlib.Path):
    if not src_dir or not src_dir.is_dir():
        return
    for item in src_dir.iterdir():
        if not item.is_file():
            continue
        name = item.name
        if name.startswith("model") and ".safetensors" in name:
            continue
        if name == "config.json":
            continue
        if any(name.endswith(ext) for ext in (".json", ".jinja", ".model", ".txt", ".py")):
            dst = dst_dir / name
            if not dst.exists():
                shutil.copy2(item, dst)


def load_model_for_sft(model_id: str, dequantize_fp8: bool, device_map: str, trust_remote_code: bool):
    from transformers import AutoConfig, AutoModelForCausalLM, FineGrainedFP8Config
    cfg = AutoConfig.from_pretrained(model_id, local_files_only=True, trust_remote_code=trust_remote_code)
    kwargs: Dict[str, Any] = {
        "dtype": torch.bfloat16,
        "local_files_only": True,
        "trust_remote_code": trust_remote_code,
    }
    if dequantize_fp8:
        kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)
    if device_map != "single":
        kwargs["device_map"] = device_map

    mtype = getattr(cfg, "model_type", "")
    if mtype in ("qwen3_5", "gemma4", "qwen4_moe"):
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
            try:
                import transformers
                cls = getattr(transformers, cls_name, None)
                if cls is not None:
                    return cls.from_pretrained(model_id, **kwargs)
            except Exception as e:
                print(f"{cls_name} fallback: {e}", flush=True)
    return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--template-kwargs", default='{"enable_thinking": false}')
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dequantize-fp8", action="store_true")
    ap.add_argument("--device-map", default="single", choices=["single", "auto"])
    ap.add_argument("--save-adapter-only", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tkw = json.loads(args.template_kwargs)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=args.trust_remote_code)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    rows = load_conversations(args.data)
    train_rows, val_rows = split_by_goal(rows, 0.0 if args.smoke else 0.1, args.seed)
    train, dropped_t = encode(tok, train_rows, tkw, args.max_len)
    val, dropped_v = encode(tok, val_rows, tkw, args.max_len)
    if args.smoke:
        train = train[:16]
    if not train:
        raise SystemExit("no training examples")

    e = train[0]
    t_ids = [i for i, l in zip(e["input_ids"], e["labels"]) if l != -100]
    decoded = tok.decode(t_ids)
    print(f"model={args.model} train_examples={len(train)} val_examples={len(val)} dropped={dropped_t+dropped_v}", flush=True)
    print(f"target={e['target']!r} decoded={decoded!r}", flush=True)
    if args.render_only:
        print("RENDER_OK", flush=True)
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = load_model_for_sft(args.model, args.dequantize_fp8, args.device_map, args.trust_remote_code)
    if args.device_map == "single":
        model = model.to(torch.device("cuda"))
    for p in model.parameters():
        p.requires_grad_(False)
    n_lora = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha)
    if n_lora == 0:
        raise SystemExit("no LoRA target modules found")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"injected LoRA into {n_lora} modules: trainable={trainable:,} / {total_params:,}", flush=True)

    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    in_dev = input_device_of(model)

    info = {
        "model": args.model, "data": args.data, "template_kwargs": tkw,
        "dequantize_fp8": args.dequantize_fp8, "device_map": args.device_map,
        "conversations_train": len(train_rows), "conversations_val": len(val_rows),
        "examples_train": len(train), "examples_val": len(val), "dropped_too_long": dropped_t + dropped_v,
        "lora_modules": n_lora, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
        "trainable_params": trainable, "total_params": total_params,
    }
    if val:
        info["val_loss_before"] = evaluate(model, val, args.batch_size, pad_id, in_dev)
        print(f"val_loss_before={info['val_loss_before']:.4f}", flush=True)

    steps_per_epoch = max(1, math.ceil(math.ceil(len(train) / args.batch_size) / args.grad_accum))
    total = 4 if args.smoke else max(1, int(round(steps_per_epoch * args.epochs)))
    warm = max(1, int(total * 0.05))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    )

    rng = random.Random(args.seed)
    t0, step, log = time.time(), 0, []
    while step < total:
        idx = list(range(len(train)))
        rng.shuffle(idx)
        for i in range(0, len(idx), args.batch_size * args.grad_accum):
            if step >= total:
                break
            opt.zero_grad(set_to_none=True)
            chunk = idx[i:i + args.batch_size * args.grad_accum]
            mbs = [chunk[j:j + args.batch_size] for j in range(0, len(chunk), args.batch_size)]
            for mb in mbs:
                ids, lab, att = collate([train[k] for k in mb], pad_id, in_dev)
                loss_sum, k = token_loss(model, ids, lab, att)
                (loss_sum / max(k, 1) / len(mbs)).backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            step += 1
            cur = float(loss_sum.detach()) / max(k, 1)
            log.append({"step": step, "loss": cur, "lr": sched.get_last_lr()[0]})
            if step == 1 or step % 10 == 0 or step == total:
                print(f"step {step}/{total} loss={cur:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.0f}s", flush=True)

    if val:
        info["val_loss_after"] = evaluate(model, val, args.batch_size, pad_id, in_dev)
        print(f"val_loss_after={info['val_loss_after']:.4f}", flush=True)
    peak_gb = [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())]
    print(f"peak_vram_gb={peak_gb}", flush=True)
    info.update({
        "optimizer_steps": total, "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum,
        "seconds": round(time.time() - t0, 2),
        "peak_vram_gb": peak_gb,
        "final_train_loss": log[-1]["loss"] if log else None,
        "log": log,
    })

    if args.smoke and not args.out:
        print("SMOKE_OK", flush=True)
        return
    if not args.out:
        raise SystemExit("--out required unless --smoke")
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_adapter_only:
        from safetensors.torch import save_file
        astate, targets = collect_lora_state_and_modules(model)
        save_file(astate, str(out_dir / "adapter_model.safetensors"))
        acfg = {
            "base_model_name_or_path": args.model,
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": 0.0,
            "peft_type": "LORA",
            "r": args.lora_r,
            "target_modules": targets,
            "task_type": "CAUSAL_LM",
        }
        (out_dir / "adapter_config.json").write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")
    else:
        merge_lora(model)
        model.config.use_cache = True
        if hasattr(model.config, "quantization_config"):
            try:
                delattr(model.config, "quantization_config")
            except Exception:
                model.config.quantization_config = None
        if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "quantization_config"):
            try:
                delattr(model.config.text_config, "quantization_config")
            except Exception:
                model.config.text_config.quantization_config = None
        model.save_pretrained(out_dir, safe_serialization=True)
        cfg_path = out_dir / "config.json"
        if cfg_path.is_file():
            cd = json.loads(cfg_path.read_text(encoding="utf-8"))
            cd.pop("quantization_config", None)
            if isinstance(cd.get("text_config"), dict):
                cd["text_config"].pop("quantization_config", None)
            cfg_path.write_text(json.dumps(cd, indent=2) + "\n", encoding="utf-8")
        tok.save_pretrained(out_dir)
        copy_auxiliary_files(resolve_local_snapshot(args.model), out_dir)
    with open(out_dir / "sft_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("SAVED", str(out_dir), flush=True)


if __name__ == "__main__":
    main()
