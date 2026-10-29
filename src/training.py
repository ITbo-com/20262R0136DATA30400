"""bi-encoder와 cross-encoder가 함께 쓰는 학습 루프.

AdamW + linear warmup, GPU에서는 AMP(fp16), gradient clipping, epoch마다 체크포인트를 저장하고
같은 폴더로 다시 실행하면 이어서 학습한다 (Colab 세션이 끊겨도 처음부터 다시 하지 않기 위해).
"""
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup


def train_loop(module: torch.nn.Module, make_batches, loss_fn, epochs: int, steps_per_epoch: int, lr: float,
               warmup_ratio: float, ckpt_dir: Path, max_steps: int | None = None) -> int:
    """make_batches(epoch) → 그 epoch의 배치 목록, loss_fn(batch) → 스칼라 loss. 마친 step 수를 돌려준다."""
    device = next(module.parameters()).device
    use_amp = device.type == "cuda"
    total = steps_per_epoch * epochs if max_steps is None else min(max_steps, steps_per_epoch * epochs)
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(total * warmup_ratio), total)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    ckpt = Path(ckpt_dir) / "last.pt"
    start_epoch = step = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=True)  # 텐서·숫자만 저장했으므로 안전 모드
        module.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, step = state["epoch"], state["step"]
        print(f"체크포인트에서 이어서 학습: epoch {start_epoch}, step {step}")

    module.train()
    for epoch in range(start_epoch, epochs):
        if step >= total:
            break
        for batch in tqdm(make_batches(epoch), desc=f"epoch {epoch + 1}/{epochs}"):
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(batch)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step >= total:
                break
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": module.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "step": step}, ckpt)
        print(f"epoch {epoch + 1} 끝 (step {step}, 마지막 loss {loss.item():.4f}) → {ckpt}")
    module.eval()
    return step
