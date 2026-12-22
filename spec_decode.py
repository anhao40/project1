#!/usr/bin/env python3
"""
P5: Greedy Speculative Decoding (HF baseline layer).

Design spec: P5/README.md §2-§5
- Draft model generates `gamma` candidate tokens autoregressively with KV cache.
- Target model verifies all `gamma` drafts (+1 bonus position) in one forward pass.
- First mismatch adopts target's argmax and crops both KV caches; full accept adds bonus token.
- Output is strictly isolated from mainline `results.csv` (writes `P5/results_spec.csv`).

Usage:
  python spec_decode.py --self-test
  python spec_decode.py --verify-correctness --target-model ... --draft-model ...
  python spec_decode.py --gamma 2 4 8 --repeat 3 --out P5/results_spec.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from bench import make_workload, peak_mem_gb

MAINLINE_CSV = Path(__file__).parent / "results.csv"

SPEC_FIELDS = [
    "run_id",
    "ts",
    "row_type",
    "gamma",
    "rep",
    "in_len",
    "out_len",
    "latency_s",
    "prefill_s",
    "decode_tok_s",
    "pure_decode_tok_s",
    "speedup_vs_hf",
    "accept_rate",
    "mean_accepted_per_round",
    "total_rounds",
    "total_draft_proposed",
    "total_draft_accepted",
    "peak_mem_gb",
    "target_model",
    "draft_model",
    "note",
]

POS_FIELDS = [
    "gamma",
    "pos",
    "rounds_with_pos",
    "accepted_count",
    "accept_rate",
    "reached_count",
    "cond_accept_rate",
]


# ---------- Guards & Helpers ----------

def check_out_path(out_path: Path) -> None:
    """Prevent accidental writes to mainline results.csv (22-column schema)."""
    if out_path.resolve() == MAINLINE_CSV.resolve():
        raise SystemExit(
            f"Refusing to write speculative decoding results to mainline {MAINLINE_CSV}.\n"
            "Use P5/results_spec.csv instead (see P5/README.md §2)."
        )


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def crop_past_key_values(past_key_values: Any, max_length: int) -> Any:
    """Truncate KV cache to exact length `max_length`.

    Supports transformers DynamicCache (has `.crop`) and legacy tuple-of-tuples caches.
    """
    if past_key_values is None:
        return None
    if max_length <= 0:
        return None
    if hasattr(past_key_values, "crop"):
        past_key_values.crop(max_length)
        return past_key_values
    if isinstance(past_key_values, tuple):
        return tuple(
            (k[..., :max_length, :], v[..., :max_length, :])
            for k, v in past_key_values
        )
    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)}")


def greedy_next_token(
    logits: torch.Tensor,
    banned_token_ids: Sequence[int] | None = None,
) -> int:
    """Select greedy argmax token from logits `[..., vocab]`, masking banned IDs."""
    step_logits = logits
    if step_logits.dim() > 1:
        step_logits = step_logits.reshape(-1, step_logits.shape[-1])[-1]
    if banned_token_ids:
        vocab = step_logits.shape[-1]
        step_logits = step_logits.clone()
        for tid in banned_token_ids:
            if 0 <= tid < vocab:
                step_logits[tid] = float("-inf")
    return int(torch.argmax(step_logits, dim=-1).item())


def extract_eos_ids(model: Any) -> tuple[int, ...]:
    """Collect EOS token IDs from generation_config or config to mimic min_new_tokens."""
    eos = None
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        eos = getattr(gen_cfg, "eos_token_id", None)
    if eos is None:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            eos = getattr(cfg, "eos_token_id", None)
    if eos is None:
        return ()
    if isinstance(eos, int):
        return (eos,)
    return tuple(int(x) for x in eos)


# ---------- Core Decoding Algorithms ----------

def target_greedy_decode(
    target_model: Any,
    prompt_ids: torch.Tensor,
    out_len: int = 128,
    banned_token_ids: Sequence[int] | None = None,
) -> tuple[list[int], float, float]:
    """Reference KV-cached greedy decoding (1 token per forward pass)."""
    if prompt_ids.dim() != 2 or prompt_ids.shape[0] != 1:
        raise ValueError(f"Expected prompt_ids shape [1, L], got {tuple(prompt_ids.shape)}")
    device = prompt_ids.device
    generated: list[int] = []

    with torch.no_grad():
        sync_if_cuda(device)
        t0 = time.perf_counter()

        out = target_model(input_ids=prompt_ids, use_cache=True)
        cache = out.past_key_values
        tok = greedy_next_token(out.logits[:, -1, :], banned_token_ids)
        generated.append(tok)

        sync_if_cuda(device)
        t_prefill = time.perf_counter()

        while len(generated) < out_len:
            cur = torch.tensor([[tok]], dtype=torch.long, device=device)
            out = target_model(input_ids=cur, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            tok = greedy_next_token(out.logits[:, -1, :], banned_token_ids)
            generated.append(tok)

        sync_if_cuda(device)
        t_end = time.perf_counter()

    return generated, t_end - t0, t_prefill - t0


def speculative_decode_greedy(
    draft_model: Any,
    target_model: Any,
    prompt_ids: torch.Tensor,
    out_len: int = 128,
    gamma: int = 4,
    banned_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Greedy draft-then-verify speculative decoding with exact KV cache management.

    Invariants at the top of each decode round (let S = accepted seq, length L):
      - target_cache holds S[0 .. L-2] (exact length L-1; None when L == 1).
      - last_token is S[L-1] (shape [1, 1], not yet in target_cache).
      - len(draft_cache) + draft_pending.shape[1] == L, matching S[0 .. L-1].
    """
    if prompt_ids.dim() != 2 or prompt_ids.shape[0] != 1:
        raise ValueError(f"Expected prompt_ids shape [1, L], got {tuple(prompt_ids.shape)}")
    if gamma < 1:
        raise ValueError(f"gamma must be >= 1, got {gamma}")
    if out_len < 1:
        raise ValueError(f"out_len must be >= 1, got {out_len}")

    device = prompt_ids.device
    prompt_len = int(prompt_ids.shape[1])
    generated: list[int] = []

    total_rounds = 0
    total_proposed = 0
    total_accepted = 0
    pos_proposed = [0] * gamma
    pos_reached = [0] * gamma
    pos_accepted = [0] * gamma

    with torch.no_grad():
        sync_if_cuda(device)
        t0 = time.perf_counter()

        # Prefill S[0 .. prompt_len-2] into both caches; keep S[prompt_len-1] pending.
        if prompt_len > 1:
            draft_cache = draft_model(
                input_ids=prompt_ids[:, :-1], use_cache=True
            ).past_key_values
            target_cache = target_model(
                input_ids=prompt_ids[:, :-1], use_cache=True
            ).past_key_values
        else:
            draft_cache = None
            target_cache = None

        last_token = prompt_ids[:, -1:]
        draft_pending = last_token

        sync_if_cuda(device)
        t_prefill = time.perf_counter()

        while len(generated) < out_len:
            remaining = out_len - len(generated)
            step_gamma = min(gamma, remaining - 1)

            # Only 1 token left: skip drafting, decode directly from target.
            if step_gamma == 0:
                t_out = target_model(
                    input_ids=last_token,
                    past_key_values=target_cache,
                    use_cache=True,
                )
                tok = greedy_next_token(t_out.logits[:, -1, :], banned_token_ids)
                generated.append(tok)
                break

            # 1) Draft autoregressively for step_gamma tokens.
            draft_ids: list[int] = []
            cur_in = draft_pending
            for _ in range(step_gamma):
                d_out = draft_model(
                    input_ids=cur_in,
                    past_key_values=draft_cache,
                    use_cache=True,
                )
                draft_cache = d_out.past_key_values
                d_tok = greedy_next_token(d_out.logits[:, -1, :], banned_token_ids)
                draft_ids.append(d_tok)
                cur_in = torch.tensor([[d_tok]], dtype=torch.long, device=device)

            # 2) Verify all step_gamma drafts (+1 bonus position) in one target forward pass.
            draft_tensor = torch.tensor([draft_ids], dtype=torch.long, device=device)
            verify_ids = torch.cat([last_token, draft_tensor], dim=1)
            t_out = target_model(
                input_ids=verify_ids,
                past_key_values=target_cache,
                use_cache=True,
            )
            target_cache = t_out.past_key_values
            t_logits = t_out.logits  # [1, step_gamma + 1, V]

            # 3) Greedy element-wise comparison; truncate on first mismatch.
            total_rounds += 1
            for i in range(step_gamma):
                pos_proposed[i] += 1

            n_accept = 0
            new_tokens: list[int] = []
            all_accepted = True
            for i in range(step_gamma):
                pos_reached[i] += 1
                t_tok = greedy_next_token(t_logits[:, i, :], banned_token_ids)
                if draft_ids[i] == t_tok:
                    n_accept += 1
                    pos_accepted[i] += 1
                    new_tokens.append(draft_ids[i])
                else:
                    new_tokens.append(t_tok)
                    all_accepted = False
                    break

            if all_accepted:
                bonus_tok = greedy_next_token(t_logits[:, step_gamma, :], banned_token_ids)
                new_tokens.append(bonus_tok)

            total_proposed += step_gamma
            total_accepted += n_accept

            # 4) Advance sequence & preserve KV cache invariants.
            generated.extend(new_tokens)
            cur_len = prompt_len + len(generated)
            last_token = torch.tensor([[new_tokens[-1]]], dtype=torch.long, device=device)
            target_cache = crop_past_key_values(target_cache, cur_len - 1)

            if all_accepted:
                # draft_cache holds S[0 .. cur_len-3] (len == cur_len - 2).
                draft_pending = torch.tensor(
                    [[draft_ids[-1], new_tokens[-1]]],
                    dtype=torch.long,
                    device=device,
                )
            else:
                # draft_cache holds S[0 .. cur_len-2] plus discarded draft tokens.
                draft_cache = crop_past_key_values(draft_cache, cur_len - 1)
                draft_pending = last_token

        sync_if_cuda(device)
        t_end = time.perf_counter()

    if len(generated) != out_len:
        raise AssertionError(f"Expected out_len={out_len}, got {len(generated)}")

    accept_rate = (total_accepted / total_proposed) if total_proposed > 0 else 0.0
    mean_acc = (total_accepted / total_rounds) if total_rounds > 0 else 0.0

    return {
        "generated_ids": generated,
        "total_rounds": total_rounds,
        "total_proposed": total_proposed,
        "total_accepted": total_accepted,
        "accept_rate": accept_rate,
        "mean_accepted_per_round": mean_acc,
        "pos_proposed": pos_proposed,
        "pos_reached": pos_reached,
        "pos_accepted": pos_accepted,
        "prefill_s": t_prefill - t0,
        "total_s": t_end - t0,
    }


# ---------- CSV Writers ----------

def write_spec_csv(out_path: Path, rows: list[dict[str, Any]]) -> None:
    check_out_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SPEC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_pos_csv(pos_path: Path, rows: list[dict[str, Any]]) -> None:
    check_out_path(pos_path)
    pos_path.parent.mkdir(parents=True, exist_ok=True)
    with pos_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=POS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build_pos_rows(
    gamma: int,
    pos_proposed: Sequence[int],
    pos_reached: Sequence[int],
    pos_accepted: Sequence[int],
) -> list[dict[str, Any]]:
    rows = []
    for i in range(gamma):
        prop = pos_proposed[i]
        reach = pos_reached[i]
        acc = pos_accepted[i]
        rows.append(
            dict(
                gamma=gamma,
                pos=i + 1,
                rounds_with_pos=prop,
                accepted_count=acc,
                accept_rate=round(acc / prop, 4) if prop > 0 else 0.0,
                reached_count=reach,
                cond_accept_rate=round(acc / reach, 4) if reach > 0 else 0.0,
            )
        )
    return rows


# ---------- Model Loading ----------

def load_hf_model(model_path: str, dtype_name: str, device: str = "cuda") -> Any:
    from transformers import AutoModelForCausalLM

    torch_dtype = getattr(torch, dtype_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device,
    )
    model.eval()
    return model


def env_note(device: torch.device) -> str:
    dev = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    import transformers
    return f"{dev}; torch={torch.__version__}; transformers={transformers.__version__}"


def first_mismatch(a: Sequence[int], b: Sequence[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


# ---------- Self-Test (CPU Mock) ----------

class _MockOutput:
    def __init__(self, logits: torch.Tensor, past_key_values: _MockCache) -> None:
        self.logits = logits
        self.past_key_values = past_key_values


class _MockCache:
    """Stores exact token history so any crop/offset bug causes immediate mismatch."""

    def __init__(self, tokens: list[int] | None = None) -> None:
        self.tokens: list[int] = list(tokens) if tokens is not None else []

    def crop(self, max_length: int) -> None:
        if max_length < len(self.tokens):
            self.tokens = self.tokens[:max_length]

    def get_seq_length(self) -> int:
        return len(self.tokens)


class _StatefulMockLM:
    """Deterministic LM whose logits depend on the entire prefix sequence."""

    def __init__(
        self,
        vocab_size: int = 256,
        mode: str = "target",
        bias_eos_id: int | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.mode = mode
        self.bias_eos_id = bias_eos_id

    def _predict_next(self, history: list[int]) -> int:
        # Strong position + full-history sensitivity detects any cache corruption.
        pos = len(history)
        h = 17
        for idx, tok in enumerate(history):
            h = (h * 131 + tok * (idx + 3) + 7) % 1000003
        target_tok = (h + pos * 19) % self.vocab_size
        if self.mode == "target":
            if self.bias_eos_id is not None and pos % 3 == 0:
                return self.bias_eos_id
            return target_tok
        if self.mode == "always_match":
            return target_tok
        if self.mode == "always_reject":
            return (target_tok + 1) % self.vocab_size
        if self.mode == "mixed":
            # Accept on ~60% of positions deterministically depending on position & hash.
            if (pos + h) % 5 in (0, 1, 2):
                return target_tok
            return (target_tok + 1) % self.vocab_size
        raise ValueError(f"Unknown mode: {self.mode}")

    def __call__(
        self,
        input_ids: torch.Tensor,
        past_key_values: _MockCache | None = None,
        use_cache: bool = True,
    ) -> _MockOutput:
        seq = list(past_key_values.tokens) if past_key_values is not None else []
        new_tokens = input_ids[0].tolist()
        logits = torch.zeros((1, len(new_tokens), self.vocab_size), dtype=torch.float32)

        for i, tok in enumerate(new_tokens):
            seq.append(int(tok))
            pred = self._predict_next(seq)
            logits[0, i, pred] = 10.0
            # Give a deterministic runner-up for EOS-masking verification.
            logits[0, i, (pred + 5) % self.vocab_size] = 5.0

        return _MockOutput(logits=logits, past_key_values=_MockCache(seq))


def run_self_test() -> int:
    print("Running P5 spec_decode.py CPU self-tests ...")
    prompt_512 = make_workload(1, 512, vocab_size=256, seed=42)
    out_len = 128

    # Test 1: All-reject (0% accept rate)
    t_lm = _StatefulMockLM(mode="target")
    d_rej = _StatefulMockLM(mode="always_reject")
    ref_ids, _, _ = target_greedy_decode(t_lm, prompt_512, out_len=out_len)
    res_rej = speculative_decode_greedy(d_rej, t_lm, prompt_512, out_len=out_len, gamma=4)
    assert res_rej["generated_ids"] == ref_ids, "all-reject mismatch"
    assert len(res_rej["generated_ids"]) == out_len
    assert res_rej["accept_rate"] == 0.0
    print("  [PASS] 1/7 all-reject (gamma=4, accept_rate=0.0, exact match, len=128)")

    # Test 2: All-accept (100% accept rate + bonus token)
    d_acc = _StatefulMockLM(mode="always_match")
    for g in (1, 2, 4, 8):
        res_acc = speculative_decode_greedy(d_acc, t_lm, prompt_512, out_len=out_len, gamma=g)
        assert res_acc["generated_ids"] == ref_ids, f"all-accept mismatch gamma={g}"
        assert len(res_acc["generated_ids"]) == out_len
        assert res_acc["accept_rate"] == 1.0
    print("  [PASS] 2/7 all-accept (gamma=1/2/4/8, accept_rate=1.0, exact match, len=128)")

    # Test 3: Mixed partial accept (context-dependent cache crop stress test)
    d_mix = _StatefulMockLM(mode="mixed")
    for g in (2, 4, 8):
        res_mix = speculative_decode_greedy(d_mix, t_lm, prompt_512, out_len=out_len, gamma=g)
        assert res_mix["generated_ids"] == ref_ids, f"mixed mismatch gamma={g}"
        assert len(res_mix["generated_ids"]) == out_len
        assert 0.0 < res_mix["accept_rate"] < 1.0
        pa = res_mix["pos_accepted"]
        assert all(pa[i] >= pa[i + 1] for i in range(len(pa) - 1)), "pos_accepted not monotonic"
        assert sum(pa) == res_mix["total_accepted"]
        assert sum(res_mix["pos_proposed"]) == res_mix["total_proposed"]
        assert abs(sum(pa) / sum(res_mix["pos_proposed"]) - res_mix["accept_rate"]) < 1e-12
    print("  [PASS] 3/7 mixed accept (gamma=2/4/8, monotonic pos stats, exact match, len=128)")

    # Test 4: Short / odd prompt lengths (including prompt_len=1)
    for plen in (1, 7):
        p = make_workload(1, plen, vocab_size=256, seed=plen)
        ref_short, _, _ = target_greedy_decode(t_lm, p, out_len=out_len)
        res_short = speculative_decode_greedy(d_mix, t_lm, p, out_len=out_len, gamma=4)
        assert res_short["generated_ids"] == ref_short, f"prompt_len={plen} mismatch"
        assert len(res_short["generated_ids"]) == out_len
    print("  [PASS] 4/7 edge prompt lengths (prompt_len=1, 7, exact match, len=128)")

    # Test 5: EOS masking prevents premature EOS and matches target greedy
    eos_id = 99
    t_eos = _StatefulMockLM(mode="target", bias_eos_id=eos_id)
    ref_eos, _, _ = target_greedy_decode(
        t_eos, prompt_512, out_len=out_len, banned_token_ids=(eos_id,)
    )
    res_eos = speculative_decode_greedy(
        d_mix, t_eos, prompt_512, out_len=out_len, gamma=4, banned_token_ids=(eos_id,)
    )
    assert eos_id not in ref_eos and eos_id not in res_eos["generated_ids"]
    assert res_eos["generated_ids"] == ref_eos
    assert len(res_eos["generated_ids"]) == out_len
    print("  [PASS] 5/7 EOS masking (eos_id=99 suppressed, exact match, len=128)")

    # Test 6: Hard boundary guard rejects writing to mainline results.csv
    blocked = False
    try:
        check_out_path(MAINLINE_CSV)
    except SystemExit:
        blocked = True
    assert blocked, "check_out_path failed to block mainline results.csv"
    print("  [PASS] 6/7 mainline results.csv write guard")

    # Test 7: CSV schema & median aggregation
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = Path(tmp) / "results_spec.csv"
        pos_csv = Path(tmp) / "acceptance_by_pos.csv"
        dummy_rows = [
            dict(
                run_id="t-0", ts="2026-12-22 00:00:00", row_type="run", gamma=4, rep=0,
                in_len=512, out_len=128, latency_s=4.0, prefill_s=0.1,
                decode_tok_s=32.0, pure_decode_tok_s=32.82, speedup_vs_hf=1.43,
                accept_rate=0.5, mean_accepted_per_round=2.0,
                total_rounds=40, total_draft_proposed=160, total_draft_accepted=80,
                peak_mem_gb=0.0, target_model="mock-t", draft_model="mock-d", note="self-test",
            )
        ]
        write_spec_csv(out_csv, dummy_rows)
        pos_rows = build_pos_rows(
            4, res_mix["pos_proposed"], res_mix["pos_reached"], res_mix["pos_accepted"]
        )
        write_pos_csv(pos_csv, pos_rows)
        with out_csv.open("r", encoding="utf-8") as f:
            assert next(csv.reader(f)) == SPEC_FIELDS
        with pos_csv.open("r", encoding="utf-8") as f:
            header = next(csv.reader(f))
            data = list(csv.reader(f))
            assert header == POS_FIELDS and len(data) == 4
    print("  [PASS] 7/7 CSV writers (SPEC_FIELDS / POS_FIELDS schema verified)")
    print("ALL 7 SELF-TESTS PASSED.")
    return 0


# ---------- Text Workload (Natural-Prompt Control) ----------

NATURAL_PROMPT_TEXT = (
    "Modern large language model (LLM) serving on a single commodity GPU requires balancing "
    "memory capacity, memory bandwidth, and compute utilization across two fundamentally distinct "
    "execution phases: prefill and autoregressive decode. During prefill, the transformer processes "
    "all prompt tokens in parallel, producing large matrix multiplications that are typically "
    "compute-bound on modern accelerators. Once the initial token is generated, the system enters "
    "the decode phase, where each forward pass processes only a single newly produced token per "
    "request while reloading the entire model weight matrix and attending over a growing key-value "
    "(KV) cache. At batch size one on a Tesla T4 GPU with 16 GB of GDDR6 memory and 320 GB/s peak "
    "bandwidth, loading a 3-billion-parameter FP16 model (~6.22 GB) sets a strict hardware roofline "
    "of roughly 51.5 tokens per second, regardless of raw FLOPs.\n\n"
    "Systems-level optimizations such as vLLM address low GPU utilization under multi-request "
    "serving through continuous batching and PagedAttention. Continuous batching dynamically "
    "inserts newly arriving requests into the active iteration rather than waiting for the slowest "
    "sequence in a static batch to complete, eliminating bubble time and multiplying throughput. "
    "PagedAttention partitions the KV cache into fixed-size physical blocks mapped through a "
    "per-sequence block table, virtually eliminating external fragmentation and allowing higher "
    "concurrency within the same VRAM budget. Weight-only quantization such as AWQ Int4 shrinks "
    "model parameters from roughly 5.79 GiB down to 1.95 GiB, converting the saved memory directly "
    "into KV cache capacity and increasing the maximum concurrent context slots on T4, even though "
    "dequantization kernels slightly reduce peak raw token throughput in FP16-compute-constrained "
    "scenarios.\n\n"
    "For single-request latency where batching cannot amortize weight reads, speculative decoding "
    "offers an orthogonal algorithmic approach. A lightweight draft model—such as Qwen2.5-0.5B—generates "
    "a short sequence of gamma candidate tokens autoregressively. The larger target model—such as "
    "Qwen2.5-3B—then evaluates all gamma candidates plus one bonus position in a single parallel "
    "verification forward pass. Under greedy decoding, comparing the draft tokens element-wise "
    "against the target argmax logits, accepting the matching prefix, replacing the first mismatch "
    "with the target argmax, and emitting a bonus token upon full acceptance guarantees exact "
    "mathematical equivalence to running the target model alone.\n\n"
    "However, real-world speedup depends heavily on three competing factors: (1) the positional "
    "acceptance rate between draft and target distributions, which naturally decays as the draft "
    "looks further ahead; (2) the relative latency of running gamma serial draft steps versus one "
    "parallel target verification step; and (3) framework and kernel-launch overhead inside an "
    "eager Python decoding loop. When gamma grows too large on a small GPU like the Tesla T4, "
    "serial draft latency and wasted rejected compute can outweigh the savings from fewer target "
    "passes, creating a clear optimal operating point or diminishing-returns elbow.\n\n"
    "Based on the background above, please provide a structured engineering analysis answering the "
    "following questions: First, why does speculative decoding improve single-request decode speed "
    "even though it executes more total FLOPs than standard autoregressive decoding? Second, what "
    "architectural and software-stack factors prevent a naive HuggingFace PyTorch implementation on "
    "a Tesla T4 from reaching the theoretical 51.5 tok/s bandwidth roofline? Third, how should a "
    "systems engineer choose the draft length gamma when migrating from a short factual Q&A workload "
    "to creative writing or code generation? Fourth, explain how KV cache cropping interacts with "
    "prefix verification and why an off-by-one bug breaks equivalence. Fifth, compare combining "
    "speculative decoding with AWQ Int4 quantization versus increasing batch size under continuous "
    "batching in production serving environments where strict tail-latency SLOs (TTFT and TPOT) "
    "must be met simultaneously across diverse traffic arrival rates and context lengths. "
    "Finally, discuss how synthetic random token benchmarks can mask true acceptance-rate decay "
    "when autoregressive models enter deterministic repetition cycles under greedy decoding, and "
    "describe a concrete evaluation protocol using real natural-language prompts, code snippets, "
    "and multi-turn dialogue workloads to measure realistic latency distributions, memory footprint, "
    "and acceptance behavior across varying draft lengths and model-size ratios."
)


def make_text_workload(model_path: str, input_len: int) -> torch.Tensor:
    """Build a deterministic natural-text prompt sliced to exact `input_len` tokens."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    ids = tokenizer(NATURAL_PROMPT_TEXT, return_tensors="pt", add_special_tokens=True).input_ids
    if ids.shape[1] < input_len:
        raise ValueError(
            f"NATURAL_PROMPT_TEXT tokenized to {ids.shape[1]} tokens < required input_len={input_len}"
        )
    return ids[:, :input_len].to(dtype=torch.long)


# ---------- Correctness Verification (B4) ----------

def run_verify_correctness(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("--verify-correctness requires CUDA GPU. Use --self-test on CPU.")
    device = torch.device("cuda")
    print(f"[B4] Loading target={args.target_model} draft={args.draft_model} ({args.dtype}) ...")
    target_model = load_hf_model(args.target_model, args.dtype, device="cuda")
    draft_model = load_hf_model(args.draft_model, args.dtype, device="cuda")
    banned_eos = extract_eos_ids(target_model)
    print(f"[B4] Banned EOS token IDs (matching min_new_tokens={args.out_len}): {banned_eos}")

    if args.prompt_mode == "text":
        prompt_ids = make_text_workload(args.target_model, args.in_len).to(device)
    else:
        prompt_ids = make_workload(1, args.in_len, seed=args.seed).to(device)
    print(f"[B4] Prompt mode={args.prompt_mode}, shape={tuple(prompt_ids.shape)}")

    # Warmup
    _ = target_greedy_decode(target_model, prompt_ids, out_len=4, banned_token_ids=banned_eos)
    _ = speculative_decode_greedy(
        draft_model, target_model, prompt_ids, out_len=4, gamma=args.gamma[0],
        banned_token_ids=banned_eos,
    )

    ref_ids, ref_s, ref_prefill_s = target_greedy_decode(
        target_model, prompt_ids, out_len=args.out_len, banned_token_ids=banned_eos
    )
    print(
        f"[B4] Target greedy baseline: len={len(ref_ids)}, "
        f"unique_tokens={len(set(ref_ids))}/{len(ref_ids)}, "
        f"latency={ref_s:.3f}s (prefill={ref_prefill_s:.3f}s), "
        f"tok/s={args.out_len / ref_s:.2f}"
    )

    # Cross-check against HF model.generate with repetition_penalty=1.0 (Qwen default is 1.05).
    with torch.no_grad():
        pad_id = banned_eos[0] if banned_eos else 0
        hf_out = target_model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=args.out_len,
            min_new_tokens=args.out_len,
            do_sample=False,
            repetition_penalty=1.0,
            top_p=None,
            top_k=None,
            temperature=None,
            pad_token_id=pad_id,
        )
    hf_ids = hf_out[0, args.in_len:].tolist()
    hf_mm = first_mismatch(hf_ids, ref_ids)
    if hf_mm is None:
        print("[B4] Cross-check HF generate(repetition_penalty=1.0) vs target_greedy_decode: EXACT MATCH")
    else:
        print(
            f"[B4] [INFO] HF generate differs from target_greedy_decode at idx={hf_mm} "
            f"(hf={hf_ids[hf_mm] if hf_mm < len(hf_ids) else None} vs "
            f"ref={ref_ids[hf_mm] if hf_mm < len(ref_ids) else None}); "
            "using target_greedy_decode as canonical greedy reference."
        )

    all_ok = True
    for g in args.gamma:
        res = speculative_decode_greedy(
            draft_model,
            target_model,
            prompt_ids,
            out_len=args.out_len,
            gamma=g,
            banned_token_ids=banned_eos,
        )
        spec_ids = res["generated_ids"]
        mm = first_mismatch(spec_ids, ref_ids)
        if mm is None:
            print(
                f"[B4] [PASS] gamma={g}: EXACT MATCH ({len(spec_ids)} tokens), "
                f"accept_rate={res['accept_rate']:.4f}, rounds={res['total_rounds']}, "
                f"tok/s={args.out_len / res['total_s']:.2f}"
            )
        else:
            all_ok = False
            print(
                f"[B4] [FAIL] gamma={g}: mismatch at idx={mm} "
                f"(spec={spec_ids[mm] if mm < len(spec_ids) else None} vs "
                f"ref={ref_ids[mm] if mm < len(ref_ids) else None})"
            )

    if not all_ok:
        return 1
    print("[B4] ALL GAMMA CORRECTNESS CHECKS PASSED.")
    return 0


# ---------- Benchmark (B5 & B6) ----------

def run_benchmark(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    pos_path = Path(args.pos_out) if args.pos_out else out_path.parent / "acceptance_by_pos.csv"
    check_out_path(out_path)
    check_out_path(pos_path)

    if not torch.cuda.is_available():
        raise SystemExit("Benchmark mode requires CUDA GPU. Use --self-test on CPU.")
    device = torch.device("cuda")
    note_base = env_note(device)
    print(f"[B5] Loading target={args.target_model} draft={args.draft_model} ({args.dtype}) ...")
    target_model = load_hf_model(args.target_model, args.dtype, device="cuda")
    draft_model = load_hf_model(args.draft_model, args.dtype, device="cuda")
    banned_eos = extract_eos_ids(target_model)
    target_name = Path(args.target_model).name
    draft_name = Path(args.draft_model).name

    if args.prompt_mode == "text":
        prompt_ids = make_text_workload(args.target_model, args.in_len).to(device)
    else:
        prompt_ids = make_workload(1, args.in_len, seed=args.seed).to(device)
    print(f"[B5] Prompt mode={args.prompt_mode}, shape={tuple(prompt_ids.shape)}")
    launch = time.strftime("%m%d-%H%M")

    # Warmup
    print(f"[B5] Warmup (gamma={args.gamma[0]}, out_len=8) ...")
    _ = speculative_decode_greedy(
        draft_model, target_model, prompt_ids, out_len=8, gamma=args.gamma[0],
        banned_token_ids=banned_eos,
    )
    sync_if_cuda(device)

    if args.also_time_target:
        ref_ids, ref_s, ref_pf = target_greedy_decode(
            target_model, prompt_ids, out_len=args.out_len, banned_token_ids=banned_eos
        )
        print(
            f"[B5] Sanity target greedy: latency={ref_s:.3f}s (prefill={ref_pf:.3f}s), "
            f"unique_tokens={len(set(ref_ids))}/{len(ref_ids)}, "
            f"tok/s={args.out_len / ref_s:.2f} (E1 HF baseline={args.baseline_tps:.2f})"
        )

    spec_rows: list[dict[str, Any]] = []
    pos_rows: list[dict[str, Any]] = []
    summary_lines: list[str] = []

    for g in args.gamma:
        gamma_runs: list[dict[str, Any]] = []
        agg_prop = [0] * g
        agg_reach = [0] * g
        agg_acc = [0] * g

        for rep in range(args.repeat):
            sync_if_cuda(device)
            torch.cuda.reset_peak_memory_stats(device)

            res = speculative_decode_greedy(
                draft_model,
                target_model,
                prompt_ids,
                out_len=args.out_len,
                gamma=g,
                banned_token_ids=banned_eos,
            )
            pmem = peak_mem_gb()

            total_s = res["total_s"]
            prefill_s = res["prefill_s"]
            decode_tps = args.out_len / total_s
            pure_tps = args.out_len / max(total_s - prefill_s, 1e-9)
            speedup = decode_tps / args.baseline_tps

            row = dict(
                run_id=f"{launch}-P5-g{g}-r{rep}",
                ts=time.strftime("%Y-%m-%d %H:%M:%S"),
                row_type="run",
                gamma=g,
                rep=rep,
                in_len=args.in_len,
                out_len=args.out_len,
                latency_s=round(total_s, 4),
                prefill_s=round(prefill_s, 4),
                decode_tok_s=round(decode_tps, 2),
                pure_decode_tok_s=round(pure_tps, 2),
                speedup_vs_hf=round(speedup, 3),
                accept_rate=round(res["accept_rate"], 4),
                mean_accepted_per_round=round(res["mean_accepted_per_round"], 4),
                total_rounds=res["total_rounds"],
                total_draft_proposed=res["total_proposed"],
                total_draft_accepted=res["total_accepted"],
                peak_mem_gb=pmem,
                target_model=target_name,
                draft_model=draft_name,
                note=f"{note_base}; prompt={args.prompt_mode}; seed={args.seed}; repeat={args.repeat}; baseline={args.baseline_tps}",
            )
            spec_rows.append(row)
            gamma_runs.append(row)

            for i in range(g):
                agg_prop[i] += res["pos_proposed"][i]
                agg_reach[i] += res["pos_reached"][i]
                agg_acc[i] += res["pos_accepted"][i]

            print(
                f"  gamma={g:<2} rep={rep}  latency={total_s:6.3f}s (pf={prefill_s:.3f}s)  "
                f"tok/s={row['decode_tok_s']:6.2f}  speedup={row['speedup_vs_hf']:.3f}x  "
                f"accept={row['accept_rate']:.4f}  rounds={res['total_rounds']:3d}  "
                f"peak_mem={pmem:.2f} GB"
            )

        med_latency = statistics.median(r["latency_s"] for r in gamma_runs)
        med_prefill = statistics.median(r["prefill_s"] for r in gamma_runs)
        med_tps = statistics.median(r["decode_tok_s"] for r in gamma_runs)
        med_pure_tps = statistics.median(r["pure_decode_tok_s"] for r in gamma_runs)
        med_speedup = round(med_tps / args.baseline_tps, 3)
        med_accept = statistics.median(r["accept_rate"] for r in gamma_runs)
        med_mean_acc = statistics.median(r["mean_accepted_per_round"] for r in gamma_runs)
        med_rounds = statistics.median(r["total_rounds"] for r in gamma_runs)
        med_prop = statistics.median(r["total_draft_proposed"] for r in gamma_runs)
        med_acc = statistics.median(r["total_draft_accepted"] for r in gamma_runs)
        med_mem = statistics.median(r["peak_mem_gb"] for r in gamma_runs)

        med_row = dict(
            run_id=f"{launch}-P5-g{g}-median",
            ts=time.strftime("%Y-%m-%d %H:%M:%S"),
            row_type="median",
            gamma=g,
            rep="median",
            in_len=args.in_len,
            out_len=args.out_len,
            latency_s=round(med_latency, 4),
            prefill_s=round(med_prefill, 4),
            decode_tok_s=round(med_tps, 2),
            pure_decode_tok_s=round(med_pure_tps, 2),
            speedup_vs_hf=med_speedup,
            accept_rate=round(med_accept, 4),
            mean_accepted_per_round=round(med_mean_acc, 4),
            total_rounds=med_rounds,
            total_draft_proposed=med_prop,
            total_draft_accepted=med_acc,
            peak_mem_gb=round(med_mem, 2),
            target_model=target_name,
            draft_model=draft_name,
            note=f"{note_base}; prompt={args.prompt_mode}; seed={args.seed}; median_of={args.repeat}; baseline={args.baseline_tps}",
        )
        spec_rows.append(med_row)
        pos_rows.extend(build_pos_rows(g, agg_prop, agg_reach, agg_acc))
        summary_lines.append(
            f"  {g:>5} | {med_accept:>10.4f} | {med_tps:>12.2f} | {med_pure_tps:>12.2f} | "
            f"{med_speedup:>9.3f}x | {med_mem:>8.2f} GB"
        )

    write_spec_csv(out_path, spec_rows)
    write_pos_csv(pos_path, pos_rows)

    print("\n=== P5 Speculative Decoding Summary (median) ===")
    print("  gamma | accept_rate | decode_tok/s | pure_tok/s   | vs_HF     | peak_mem")
    print("  " + "-" * 72)
    for line in summary_lines:
        print(line)
    print(f"\nWrote {len(spec_rows)} rows -> {out_path}")
    print(f"Wrote {len(pos_rows)} rows -> {pos_path}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P5 Greedy Speculative Decoding benchmark")
    p.add_argument("--gamma", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--in-len", type=int, default=512)
    p.add_argument("--out-len", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt-mode", choices=["synthetic", "text"], default="synthetic")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--target-model", default="/root/bayes-tmp/models/qwen2.5-3b")
    p.add_argument("--draft-model", default="/root/bayes-tmp/models/qwen2.5-0.5b")
    p.add_argument("--baseline-tps", type=float, default=22.38)
    p.add_argument("--out", default="P5/results_spec.csv")
    p.add_argument("--pos-out", default=None)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--verify-correctness", action="store_true")
    p.add_argument("--also-time-target", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        sys.exit(run_self_test())
    if args.verify_correctness:
        sys.exit(run_verify_correctness(args))
    sys.exit(run_benchmark(args))


if __name__ == "__main__":
    main()
