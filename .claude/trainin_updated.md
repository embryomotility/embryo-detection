# Training Script Updates — objectdetector_maskrcnn.py

## Summary of Changes

File: `scripts/objectdetector_maskrcnn.py`

### 1. Separate Train/Test Transforms
- Replaced single `get_transform()` with `get_train_transform(use_augmentation)` and `get_test_transform()`
- Test dataset now uses a fixed, deterministic pipeline — COCO mAP is reproducible across runs
- Training augmentations (when `--augment` is set):
  - `RandomPhotometricDistort` — models session-to-session Kohler illumination drift
  - `RandomHorizontalFlip` — valid for C. elegans L1 (no L-R asymmetry)

### 2. Mixed Precision Training
- New flag: `--mixed_precision`
- Creates a `torch.cuda.amp.GradScaler`; passes it to `train_one_epoch` (engine already handles autocast)
- GPU only; ~30–50% speed/memory improvement on Tensor Core hardware

### 3. Periodic Checkpointing
- New arg: `--checkpoint_interval N` (default 0 = disabled)
- New function: `save_checkpoint()` — saves model + optimizer + scheduler + epoch + optional scaler
- Final `torch.save(model.state_dict(), ...)` preserved for inference compatibility with `detector.py`

### 4. Gradient Clipping
- New arg: `--grad_clip` (default 0.0 = disabled; recommended starting value: 10.0)
- Registered via `optimizer.register_step_pre_hook` (requires PyTorch >= 2.0; warns and skips otherwise)
- Prevents exploding gradients from randomly-initialized RPN/ROI heads early in training

### 5. Exposed LR Schedule Args
- `--lr` (default 0.005) — initial SGD learning rate
- `--lr_step_size` (default 3) — decay every N epochs
- `--lr_gamma` (default 0.1) — decay multiplier

  > Note: the original hardcoded `StepLR(step_size=3, gamma=0.1)` drops LR to <0.001% of initial after 6 epochs, effectively stopping learning for runs longer than ~10 epochs. These args allow tuning without editing source.

---

## New CLI Usage

```bash
# Minimal (backward-compatible, unchanged behavior)
python scripts/objectdetector_maskrcnn.py train config.ini

# Full recommended training run
python scripts/objectdetector_maskrcnn.py train config.ini \
    --num_epochs 20 \
    --augment \
    --mixed_precision \
    --checkpoint_interval 5 \
    --grad_clip 10.0 \
    --lr_step_size 7 \
    --lr_gamma 0.1
```
