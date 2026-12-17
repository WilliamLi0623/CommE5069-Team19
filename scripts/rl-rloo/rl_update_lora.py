"""Pure-PyTorch LoRA GRPO / RLOO policy updater for Gemma-4 / Qwen3.5 / Qwen3 models.

Key design properties:
  1. Persistent LoRA state (`--lora-state`): loads the frozen base model in BF16 each iteration,
     restores LoRA (A, B) + AdamW momentum from `lora_state.pt`, and toggles `lora_enabled=False`
     to evaluate exact base-model reference log-probs (`logp_ref`) with ZERO extra VRAM.
  2. Length-unbiased episodic weighting: each active episode receives total weight 1.0 across its
     selected action steps (`w_{g,t} = 1 / n_steps_g`), preserving exact zero-sum group advantages
     (`sum_g sum_t w_{g,t} A_g = 0`) across variable-length (e.g. 4-step solve vs 30-step fail) trajectories
     and never positively reinforcing invalid-syntax replies.
  3. Action-slice log-probs (`logits_to_keep = T + 1` with automatic slice fallback): avoids materializing
     float32 logits over 8k+ prompt tokens on 262k-vocab models (~33 MB vs ~22 GB VRAM).
  4. Atomically exports merged BF16 `current_vllm_ckpt/` (+ auxiliary tokenizer/template files) for `vllm serve`.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import pathlib
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.lora_enabled: bool = True
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.lora_enabled:
            return base_out
        dx = x.to(torch.float32) @ self.lora_A.t() @ self.lora_B.t()
        return base_out + dx.to(base_out.dtype) * self.scale

    @torch.no_grad()
    def merge_and_unwrap(self) -> nn.Linear:
        delta = (self.lora_B @ self.lora_A) * self.scale
        self.base.weight.data += delta.to(self.base.weight.dtype)
        return self.base


def inject_lora(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    target_suffixes: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "out_proj",
    ),
) -> int:
    replaced = 0
    for name, mod in list(model.named_modules()):
        if any(skip in name for skip in ("vision", "visual", "audio", "lm_head", "embed")):
            continue
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in target_suffixes:
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], LoRALinear(mod, r=r, alpha=alpha))
            replaced += 1
    return replaced


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.lora_enabled = enabled


def merge_lora(model: nn.Module) -> None:
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRALinear):
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], mod.merge_and_unwrap())


def extract_lora_weights(model: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    out: Dict[str, Dict[str, torch.Tensor]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            out[name] = {
                "lora_A": mod.lora_A.detach().cpu().clone(),
                "lora_B": mod.lora_B.detach().cpu().clone(),
            }
    return out


def load_lora_weights(model: nn.Module, state: Dict[str, Dict[str, torch.Tensor]]) -> int:
    loaded = 0
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear) and name in state:
            mod.lora_A.data.copy_(state[name]["lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.data.copy_(state[name]["lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
            loaded += 1
    if loaded != len(state):
        raise RuntimeError(f"LoRA state mismatch: loaded {loaded} modules, expected {len(state)}")
    return loaded


def compute_group_advantages(
    episodes: List[Dict[str, Any]],
    algo: str = "grpo",
    flat_tol: float = 1e-5,
) -> List[float]:
    """Compute per-episode group-relative advantages A_g for grouped rollouts.

    Groups by (env/task, seed). Within every group, sum_g A_g == 0.0 up to floating-point precision.
    """
    if algo not in ("grpo", "rloo"):
        raise ValueError(f"Unknown algo: {algo!r}")
    groups: Dict[Tuple[str, int], List[int]] = {}
    for idx, ep in enumerate(episodes):
        key = (str(ep.get("env") or ep.get("task")), int(ep["seed"]))
        groups.setdefault(key, []).append(idx)

    advs = [0.0] * len(episodes)
    raw_active: List[int] = []

    for idxs in groups.values():
        rets = [float(episodes[i]["episode_return"]) for i in idxs]
        G = len(rets)
        if G < 2 or (max(rets) - min(rets)) < flat_tol:
            continue
        if algo == "grpo":
            mean_r = sum(rets) / G
            var_r = sum((r - mean_r) ** 2 for r in rets) / G
            std_r = math.sqrt(var_r)
            for i, r in zip(idxs, rets):
                advs[i] = (r - mean_r) / (std_r + 1e-4)
        else:
            tot_r = sum(rets)
            for i, r in zip(idxs, rets):
                loo_mean = (tot_r - r) / (G - 1)
                advs[i] = r - loo_mean
            raw_active.extend(idxs)

    if algo == "rloo" and raw_active:
        vals = [advs[i] for i in raw_active]
        mean_v = sum(vals) / len(vals)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals))
        scale = 1.0 / (std_v + 1e-4)
        for i in raw_active:
            advs[i] *= scale

    return advs


def render_single_turn(
    tok: Any,
    messages: List[Dict[str, str]],
    tkw: Dict[str, Any],
) -> Tuple[List[int], List[int]]:
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("Expected messages ending with assistant reply")
    reply = messages[-1]["content"]
    if not reply or not reply.strip():
        raise ValueError("Empty assistant reply")
    prompt_str = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, **tkw)
    full_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **tkw)
    if not full_str.startswith(prompt_str):
        raise ValueError("chat template mismatch: full does not start with prompt")
    target_str = full_str[len(prompt_str) :]
    if reply not in target_str:
        raise ValueError("chat template dropped assistant content")
    p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    t_ids = tok(target_str, add_special_tokens=False)["input_ids"]
    if not p_ids or not t_ids:
        raise ValueError("Empty tokenized prompt or target")
    return p_ids, t_ids


def stratify_indices(n: int, k: int) -> List[int]:
    if k <= 0 or n <= k:
        return list(range(n))
    if k == 1:
        return [0]
    chosen = sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})
    idx = 0
    while len(chosen) < k and idx < n:
        if idx not in chosen:
            chosen.append(idx)
        idx += 1
    return sorted(chosen[:k])


def build_transitions(
    episodes: List[Dict[str, Any]],
    advantages: Sequence[float],
    tok: Any,
    tkw: Dict[str, Any],
    max_len: int = 10240,
    steps_per_episode: int = 8,
    adv_tol: float = 1e-5,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Build length-unbiased token transitions from grouped rollout episodes.

    Each usable active episode contributes total weight 1.0 split evenly across its selected turns.
    If any episode in a group yields 0 usable turns (e.g. all > max_len), that group's advantages
    are re-centered across the remaining episodes in the group so group zero-sum holds strictly.
    """
    stats = {
        "episodes_total": len(episodes),
        "episodes_active": 0,
        "episodes_usable": 0,
        "turns_skipped_pos_invalid": 0,
        "turns_dropped_too_long": 0,
        "turns_dropped_template": 0,
        "transitions_kept": 0,
    }

    ep_turns: List[List[Tuple[List[int], List[int], Dict[str, Any]]]] = [[] for _ in episodes]
    groups: Dict[Tuple[str, int], List[int]] = {}

    for ep_idx, (ep, adv) in enumerate(zip(episodes, advantages)):
        key = (str(ep.get("env") or ep.get("task")), int(ep["seed"]))
        groups.setdefault(key, []).append(ep_idx)
        if abs(adv) < adv_tol:
            continue
        stats["episodes_active"] += 1
        candidates: List[Tuple[List[int], List[int], Dict[str, Any]]] = []
        for turn in ep.get("turns", []):
            raw_reply = (turn.get("raw_reply") or "").strip()
            if not raw_reply:
                stats["turns_dropped_template"] += 1
                continue
            if turn.get("invalid", False) and adv > 0.0:
                stats["turns_skipped_pos_invalid"] += 1
                continue
            try:
                p_ids, t_ids = render_single_turn(tok, turn["messages"], tkw)
            except Exception:
                stats["turns_dropped_template"] += 1
                continue
            if len(p_ids) + len(t_ids) > max_len:
                stats["turns_dropped_too_long"] += 1
                continue
            candidates.append((p_ids, t_ids, turn))

        if candidates:
            sel = stratify_indices(len(candidates), steps_per_episode)
            ep_turns[ep_idx] = [candidates[j] for j in sel]

    transitions: List[Dict[str, Any]] = []
    for key, idxs in groups.items():
        usable = [i for i in idxs if ep_turns[i]]
        if len(usable) < 2:
            continue
        usable_advs = [float(advantages[i]) for i in usable]
        if max(usable_advs) - min(usable_advs) < adv_tol:
            continue
        # Re-center across usable episodes in the group so sum_{i in usable} adj_adv_i == 0.0 exactly.
        mean_a = sum(usable_advs) / len(usable_advs)
        for i in usable:
            adj_a = float(advantages[i]) - mean_a
            if abs(adj_a) < adv_tol:
                continue
            stats["episodes_usable"] += 1
            turns_i = ep_turns[i]
            w = 1.0 / len(turns_i)
            for p_ids, t_ids, turn_meta in turns_i:
                transitions.append(
                    {
                        "prompt_len": len(p_ids),
                        "target_len": len(t_ids),
                        "input_ids": p_ids + t_ids,
                        "advantage": adj_a,
                        "weight": w,
                        "task": episodes[i].get("task"),
                        "seed": int(episodes[i]["seed"]),
                        "t": int(turn_meta.get("t", 0)),
                    }
                )

    stats["transitions_kept"] = len(transitions)
    return transitions, stats


def supports_logits_to_keep(model: nn.Module) -> bool:
    try:
        sig = inspect.signature(model.forward)
        return "logits_to_keep" in sig.parameters
    except Exception:
        return False


def action_token_logprobs(
    model: nn.Module,
    input_ids: Sequence[int],
    prompt_len: int,
    target_len: int,
    device: torch.device,
    use_logits_to_keep: bool = True,
) -> torch.Tensor:
    """Compute per-token log pi(y_t | x, y_{<t}) for ONLY the `target_len` action tokens (shape: [target_len])."""
    L = len(input_ids)
    assert prompt_len >= 1 and target_len >= 1 and prompt_len + target_len == L
    ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    att = torch.ones_like(ids)

    use_amp = device.type == "cuda"
    kwargs: Dict[str, Any] = {"input_ids": ids, "attention_mask": att}
    if use_logits_to_keep:
        kwargs["logits_to_keep"] = target_len + 1

    if use_amp:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw_logits = model(**kwargs).logits
    else:
        raw_logits = model(**kwargs).logits

    if raw_logits.size(1) == target_len + 1:
        pred_logits = raw_logits[0, :-1, :].float()
    else:
        pred_logits = raw_logits[0, prompt_len - 1 : L - 1, :].float()

    log_probs = F.log_softmax(pred_logits, dim=-1)
    tgt = ids[0, prompt_len:L].unsqueeze(-1)
    return log_probs.gather(-1, tgt).squeeze(-1)


def grpo_token_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    advantage: float,
    weight: float,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    log_ratio = torch.clamp(logp_new - logp_old, -10.0, 10.0)
    ratio = torch.exp(log_ratio)
    adv_t = torch.as_tensor(advantage, dtype=ratio.dtype, device=ratio.device)
    unclipped = ratio * adv_t
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
    surr = torch.minimum(unclipped, clipped)

    # Non-negative unbiased Schulman k3 KL estimator: exp(logp_ref - logp_new) - (logp_ref - logp_new) - 1 >= 0
    log_ref_ratio = torch.clamp(logp_ref - logp_new, -10.0, 10.0)
    kl = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0

    token_obj = -surr + kl_beta * kl
    loss = weight * token_obj.mean()

    with torch.no_grad():
        clipped_mask = ((ratio < 1.0 - clip_eps) & (adv_t < 0)) | ((ratio > 1.0 + clip_eps) & (adv_t > 0))
        metrics = {
            "loss": float(loss.item()),
            "surr": float(surr.mean().item()),
            "kl": float(kl.mean().item()),
            "ratio_mean": float(ratio.mean().item()),
            "clip_frac": float(clipped_mask.float().mean().item()),
        }
    return loss, metrics


def resolve_local_snapshot(model_id: str) -> Optional[pathlib.Path]:
    p = pathlib.Path(model_id)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    try:
        return pathlib.Path(snapshot_download(model_id, local_files_only=True))
    except Exception:
        return None


def copy_auxiliary_files(src_dir: Optional[pathlib.Path], dst_dir: pathlib.Path) -> None:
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


def load_base_model(model_id: str) -> nn.Module:
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
    if getattr(cfg, "model_type", "") in ("qwen3_5", "gemma4"):
        try:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=torch.bfloat16, local_files_only=True
            )
        except Exception as e:
            print("AutoModelForImageTextToText fallback to AutoModelForCausalLM:", e, flush=True)
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True)


def atomic_export_merged_ckpt(
    model: nn.Module,
    tok: Any,
    base_model_id: str,
    out_ckpt_dir: pathlib.Path,
) -> None:
    merge_lora(model)
    model.config.use_cache = True
    tmp_dir = out_ckpt_dir.parent / (out_ckpt_dir.name + ".tmp")
    old_dir = out_ckpt_dir.parent / (out_ckpt_dir.name + ".old")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    if old_dir.exists():
        shutil.rmtree(old_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(tmp_dir, safe_serialization=True)
    tok.save_pretrained(tmp_dir)
    copy_auxiliary_files(resolve_local_snapshot(base_model_id), tmp_dir)

    if out_ckpt_dir.exists():
        out_ckpt_dir.rename(old_dir)
    tmp_dir.rename(out_ckpt_dir)
    if old_dir.exists():
        shutil.rmtree(old_dir)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Pure-PyTorch LoRA GRPO/RLOO updater.")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--rollouts-jsonl", required=True)
    ap.add_argument("--lora-state", required=True, help="Persistent lora_state.pt path across RL iterations")
    ap.add_argument("--out-ckpt", default=None, help="Merged BF16 vLLM serving directory (e.g. current_vllm_ckpt)")
    ap.add_argument("--out-info", required=True, help="Per-iteration train_update.json summary path")
    ap.add_argument("--save-iter-adapter", default=None, help="Optional lightweight per-iter lora_adapter.pt copy")
    ap.add_argument("--algo", choices=["grpo", "rloo"], default="grpo")
    ap.add_argument("--iter", type=int, default=0)
    ap.add_argument("--template-kwargs", default='{"enable_thinking": false}')
    ap.add_argument("--inner-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--max-len", type=int, default=10240)
    ap.add_argument("--steps-per-episode", type=int, default=8)
    ap.add_argument("--max-transitions", type=int, default=512)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer

    t0 = time.time()
    tkw = json.loads(args.template_kwargs)
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)

    with open(args.rollouts_jsonl, encoding="utf-8") as f:
        episodes = [json.loads(line) for line in f if line.strip()]

    advantages = compute_group_advantages(episodes, algo=args.algo)
    transitions, stats = build_transitions(
        episodes=episodes,
        advantages=advantages,
        tok=tok,
        tkw=tkw,
        max_len=args.max_len,
        steps_per_episode=args.steps_per_episode,
    )

    rng = random.Random(args.seed + args.iter * 1009)
    if args.max_transitions and len(transitions) > args.max_transitions:
        # Subsample whole groups rather than individual transitions so zero-sum group balance stays exact!
        by_grp: Dict[Tuple[Any, int], List[Dict[str, Any]]] = {}
        for tr in transitions:
            by_grp.setdefault((tr["task"], tr["seed"]), []).append(tr)
        grp_keys = sorted(by_grp.keys())
        rng.shuffle(grp_keys)
        kept: List[Dict[str, Any]] = []
        for gk in grp_keys:
            if kept and len(kept) + len(by_grp[gk]) > args.max_transitions:
                continue
            kept.extend(by_grp[gk])
        transitions = kept

    if args.smoke:
        transitions = transitions[:16]

    net_weighted_adv = sum(tr["weight"] * tr["advantage"] for tr in transitions)
    print(
        f"[RL-UPDATE] iter={args.iter} algo={args.algo} active_eps={stats['episodes_active']}/{stats['episodes_total']} "
        f"usable_eps={stats['episodes_usable']} transitions={len(transitions)} net_w_adv={net_weighted_adv:.3e}",
        flush=True,
    )

    if args.render_only:
        if transitions:
            tr0 = transitions[0]
            decoded_tgt = tok.decode(tr0["input_ids"][tr0["prompt_len"] :])
            print(f"RENDER_SAMPLE prompt_len={tr0['prompt_len']} target_len={tr0['target_len']} target={decoded_tgt!r}")
        print("RENDER_OK", flush=True)
        return

    random.seed(args.seed + args.iter)
    torch.manual_seed(args.seed + args.iter)
    device = torch.device("cuda")
    model = load_base_model(args.base_model).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    n_lora = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha)
    if n_lora == 0:
        raise SystemExit("No LoRA target modules found")

    lora_params = [p for p in model.parameters() if p.requires_grad]
    trainable_cnt = sum(p.numel() for p in lora_params)
    total_cnt = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.0)

    lora_state_p = pathlib.Path(args.lora_state)
    global_opt_step = 0
    restored_prev = False
    if lora_state_p.exists():
        ckpt = torch.load(lora_state_p, map_location="cpu", weights_only=False)
        load_lora_weights(model, ckpt["lora_weights"])
        if "optimizer" in ckpt and ckpt["optimizer"] is not None:
            opt.load_state_dict(ckpt["optimizer"])
            for pg in opt.param_groups:
                pg["lr"] = args.lr
        global_opt_step = int(ckpt.get("global_opt_step", 0))
        restored_prev = True
        print(f"Restored persistent LoRA state from {lora_state_p} (global_opt_step={global_opt_step})", flush=True)

    use_ltk = supports_logits_to_keep(model)
    step_logs: List[Dict[str, Any]] = []

    if transitions:
        # Normalize weights so mean(weight) == 1.0 while preserving exact zero-sum ratio across groups.
        mean_w = sum(tr["weight"] for tr in transitions) / len(transitions)
        for tr in transitions:
            tr["norm_weight"] = tr["weight"] / max(mean_w, 1e-8)

        # Precompute rollout-policy logp_old (LoRA ON) and base-reference logp_ref (LoRA OFF) under no_grad.
        model.eval()
        t_pre = time.time()
        with torch.no_grad():
            set_lora_enabled(model, True)
            for tr in transitions:
                tr["logp_old"] = action_token_logprobs(
                    model, tr["input_ids"], tr["prompt_len"], tr["target_len"], device, use_ltk
                ).detach()
            if restored_prev:
                set_lora_enabled(model, False)
                for tr in transitions:
                    tr["logp_ref"] = action_token_logprobs(
                        model, tr["input_ids"], tr["prompt_len"], tr["target_len"], device, use_ltk
                    ).detach()
                set_lora_enabled(model, True)
            else:
                for tr in transitions:
                    tr["logp_ref"] = tr["logp_old"].clone()
        print(f"Precomputed logp_old & logp_ref for {len(transitions)} transitions in {time.time()-t_pre:.1f}s", flush=True)

        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        model.train()
        set_lora_enabled(model, True)

        for ep_i in range(max(1, int(args.inner_epochs))):
            order = list(range(len(transitions)))
            rng.shuffle(order)
            for start in range(0, len(order), args.grad_accum):
                chunk = order[start : start + args.grad_accum]
                opt.zero_grad(set_to_none=True)
                agg_m = {"loss": 0.0, "surr": 0.0, "kl": 0.0, "ratio_mean": 0.0, "clip_frac": 0.0}
                for idx in chunk:
                    tr = transitions[idx]
                    logp_new = action_token_logprobs(
                        model, tr["input_ids"], tr["prompt_len"], tr["target_len"], device, use_ltk
                    )
                    loss, m = grpo_token_loss(
                        logp_new=logp_new,
                        logp_old=tr["logp_old"],
                        logp_ref=tr["logp_ref"],
                        advantage=tr["advantage"],
                        weight=tr["norm_weight"],
                        clip_eps=args.clip_eps,
                        kl_beta=args.kl_beta,
                    )
                    (loss / len(chunk)).backward()
                    for k_m in agg_m:
                        agg_m[k_m] += m[k_m] / len(chunk)

                grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                opt.step()
                global_opt_step += 1
                agg_m["grad_norm"] = round(grad_norm, 5)
                agg_m["opt_step"] = global_opt_step
                step_logs.append(agg_m)
                print(
                    f"  [opt_step {global_opt_step}] loss={agg_m['loss']:.4f} surr={agg_m['surr']:.4f} "
                    f"kl={agg_m['kl']:.5f} ratio={agg_m['ratio_mean']:.4f} clip={agg_m['clip_frac']:.3f} "
                    f"gnorm={grad_norm:.3f}",
                    flush=True,
                )

    lora_weights_cpu = extract_lora_weights(model)
    lora_state_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_state = lora_state_p.with_suffix(".pt.tmp")
    torch.save(
        {
            "iter": args.iter,
            "global_opt_step": global_opt_step,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_weights": lora_weights_cpu,
            "optimizer": opt.state_dict(),
        },
        tmp_state,
    )
    tmp_state.replace(lora_state_p)

    if args.save_iter_adapter:
        adap_p = pathlib.Path(args.save_iter_adapter)
        adap_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"iter": args.iter, "lora_weights": lora_weights_cpu}, adap_p)

    if args.out_ckpt:
        atomic_export_merged_ckpt(model, tok, args.base_model, pathlib.Path(args.out_ckpt))
        print(f"Exported merged BF16 vLLM checkpoint -> {args.out_ckpt}", flush=True)

    info = {
        "finished_normally": True,
        "iter": args.iter,
        "algo": args.algo,
        "base_model": args.base_model,
        "restored_prev_lora": restored_prev,
        "lora_modules": n_lora,
        "trainable_params": trainable_cnt,
        "total_params": total_cnt,
        "logits_to_keep_enabled": use_ltk,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "clip_eps": args.clip_eps,
        "kl_beta": args.kl_beta,
        "stats": stats,
        "transitions_trained": len(transitions),
        "net_weighted_advantage": round(float(net_weighted_adv), 8),
        "optimizer_steps_this_iter": len(step_logs),
        "global_opt_step": global_opt_step,
        "mean_kl": round(sum(x["kl"] for x in step_logs) / len(step_logs), 6) if step_logs else 0.0,
        "mean_clip_frac": round(sum(x["clip_frac"] for x in step_logs) / len(step_logs), 5) if step_logs else 0.0,
        "seconds": round(time.time() - t0, 2),
        "step_logs": step_logs,
    }
    out_info_p = pathlib.Path(args.out_info)
    out_info_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_info = out_info_p.with_suffix(".json.tmp")
    tmp_info.write_text(json.dumps(info, indent=2), encoding="utf-8")
    tmp_info.replace(out_info_p)
    print(f"[RL-UPDATE DONE] iter={args.iter} steps={len(step_logs)} elapsed={info['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
