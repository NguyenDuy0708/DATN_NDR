"""Script huấn luyện Transfer Learning & Fine-tuning 2 giai đoạn (MobileNetV2, EfficientNetB0, ResNet50)."""

import argparse
import csv
import gc
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ai.configs.dataset_config import ARTIFACTS_DIR, CLASS_KEYS, DATA_PROCESSED_DIR, RANDOM_SEED
from ai.configs.train_config import TrainConfig
from ai.datasets.pytorch_dataset import VegetableDataset, build_transforms, discover_active_classes
from ai.evaluate import evaluate_model
from ai.models.baseline_cnn import count_trainable_parameters
from ai.models.transfer_models import (
    create_model,
    freeze_backbone,
    get_optimizer_param_groups,
    get_recommended_batch_size,
    unfreeze_for_finetuning,
)
from ai.train_baseline import (
    plot_learning_curves,
    save_class_names,
    set_seed,
    train_one_epoch,
    validate_one_epoch,
)

TRANSFER_MODELS: tuple[str, ...] = ("mobilenet_v2", "efficientnet_b0", "resnet50")


def run_transfer_training(
    model_name: str,
    warmup_epochs: int = 5,
    finetune_epochs: int = 20,
    batch_size: int | None = None,
    head_lr: float = 1e-3,
    backbone_lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 6,
    num_workers: int = 0,
    use_amp: bool = True,
    pretrained: bool = True,
    processed_dir: Path = DATA_PROCESSED_DIR,
    output_root: Path = ARTIFACTS_DIR,
    seed: int = RANDOM_SEED,
) -> dict:
    """Huấn luyện mô hình Transfer Learning qua 2 pha: Warm-up Head -> Fine-tuning Backbone."""
    if model_name not in TRANSFER_MODELS:
        raise ValueError(f"Chỉ hỗ trợ các mô hình Transfer Learning: {TRANSFER_MODELS}")

    set_seed(seed)
    output_dir = output_root / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = use_amp and device.type == "cuda"
    effective_batch_size = batch_size or get_recommended_batch_size(model_name)

    print(f"\n=== HUẤN LUYỆN {model_name.upper()} (2-STAGE TRANSFER LEARNING) ===")
    print(f"Thiết bị: {device} | AMP: {amp_enabled} | Batch size: {effective_batch_size}")

    train_dir = processed_dir / "train"
    val_dir = processed_dir / "val"
    test_dir = processed_dir / "test"

    class_names = discover_active_classes(train_dir)
    if len(class_names) < len(CLASS_KEYS):
        print(
            f"[Cảnh báo] Đang huấn luyện trên {len(class_names)}/{len(CLASS_KEYS)} lớp có dữ liệu."
        )

    cfg = TrainConfig(image_size=224, batch_size=effective_batch_size, num_workers=num_workers)
    train_tf, eval_tf = build_transforms(image_size=cfg.image_size)
    train_ds = VegetableDataset(train_dir, class_names=class_names, transform=train_tf)
    val_ds = VegetableDataset(val_dir, class_names=class_names, transform=eval_tf)
    test_ds = VegetableDataset(test_dir, class_names=class_names, transform=eval_tf)

    if len(val_ds) == 0:
        raise ValueError(f"Tập validation ({val_dir}) đang rỗng.")

    save_class_names(class_names, output_dir / "class_names.json")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=effective_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = create_model(model_name=model_name, num_classes=len(class_names), pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, float]] = []
    best_ckpt_path = output_dir / "best_model.pth"

    def _save_if_best(epoch_idx: int, val_acc: float, val_loss: float) -> bool:
        nonlocal best_val_acc, best_val_loss, best_epoch
        improved = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch_idx
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": cfg.image_size,
                    "best_epoch": best_epoch,
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                },
                best_ckpt_path,
            )
        return improved

    start_time = time.perf_counter()
    global_epoch = 0

    # --- PHA 1: Feature Extraction (Đóng băng Backbone, chỉ huấn luyện Classifier Head) ---
    if warmup_epochs > 0:
        freeze_backbone(model, model_name)
        print(f"[Pha 1 - Warm-up] Tham số huấn luyện: {count_trainable_parameters(model):,}")
        optimizer_p1 = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=head_lr,
            weight_decay=weight_decay,
        )
        for _ in range(warmup_epochs):
            global_epoch += 1
            tr_loss, tr_acc = train_one_epoch(
                model, train_loader, criterion, optimizer_p1, device, scaler, amp_enabled
            )
            va_loss, va_acc = validate_one_epoch(model, val_loader, criterion, device, amp_enabled)
            _save_if_best(global_epoch, va_acc, va_loss)
            history.append(
                {
                    "epoch": global_epoch,
                    "phase": "warmup",
                    "train_loss": round(tr_loss, 5),
                    "train_acc": round(tr_acc, 5),
                    "val_loss": round(va_loss, 5),
                    "val_acc": round(va_acc, 5),
                    "lr": head_lr,
                }
            )
            print(
                f"[Warm-up] Ep {global_epoch:02d} | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:5.2f}% | "
                f"Val Loss: {va_loss:.4f} Acc: {va_acc*100:5.2f}%"
            )

    # --- PHA 2: Fine-tuning (Mở khóa tầng sâu Backbone với Learning Rate nhỏ hơn 10x) ---
    if finetune_epochs > 0:
        unfreeze_for_finetuning(model, model_name, unfreeze_fraction=0.35)
        print(f"[Pha 2 - Fine-tune] Tham số huấn luyện: {count_trainable_parameters(model):,}")
        param_groups = get_optimizer_param_groups(
            model,
            model_name=model_name,
            head_lr=head_lr * 0.3,
            backbone_lr=backbone_lr,
        )
        optimizer_p2 = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer_p2, mode="max", factor=0.5, patience=3
        )
        no_improve = 0

        for _ in range(finetune_epochs):
            global_epoch += 1
            tr_loss, tr_acc = train_one_epoch(
                model, train_loader, criterion, optimizer_p2, device, scaler, amp_enabled
            )
            va_loss, va_acc = validate_one_epoch(model, val_loader, criterion, device, amp_enabled)
            scheduler.step(va_acc)
            current_lr = optimizer_p2.param_groups[0]["lr"]

            if _save_if_best(global_epoch, va_acc, va_loss):
                no_improve = 0
            else:
                no_improve += 1

            history.append(
                {
                    "epoch": global_epoch,
                    "phase": "finetune",
                    "train_loss": round(tr_loss, 5),
                    "train_acc": round(tr_acc, 5),
                    "val_loss": round(va_loss, 5),
                    "val_acc": round(va_acc, 5),
                    "lr": current_lr,
                }
            )
            print(
                f"[Fine-tune] Ep {global_epoch:02d} | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:5.2f}% | "
                f"Val Loss: {va_loss:.4f} Acc: {va_acc*100:5.2f}% | LR: {current_lr:.1e}"
            )
            if no_improve >= patience:
                print(f"Early stopping tại epoch {global_epoch}.")
                break

    elapsed_sec = time.perf_counter() - start_time
    print(f"Hoàn tất {model_name} sau {elapsed_sec:.1f}s | Best Val Acc: {best_val_acc*100:.2f}% (Ep {best_epoch})")

    history_csv = output_dir / "history.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "phase", "train_loss", "train_acc", "val_loss", "val_acc", "lr"]
        )
        writer.writeheader()
        writer.writerows(history)

    plot_learning_curves(history, output_dir / "learning_curves.png", title_prefix=model_name)

    result: dict = {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "checkpoint_path": str(best_ckpt_path),
    }

    if len(test_ds) > 0:
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_loader = DataLoader(
            test_ds,
            batch_size=effective_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        test_metrics = evaluate_model(
            model=model,
            dataloader=test_loader,
            class_names=class_names,
            device=device,
            output_dir=output_dir,
            split_name="test",
            model_label=model_name,
        )
        result["test_metrics"] = test_metrics
        print(
            f"[{model_name}] Test Accuracy: {test_metrics['accuracy']*100:.2f}% | "
            f"F1-Macro: {test_metrics['f1_macro']*100:.2f}% | "
            f"Latency: {test_metrics['avg_inference_ms_per_image']:.2f} ms/ảnh"
        )

    # Giải phóng VRAM sạch sẽ sau mỗi mô hình (quan trọng cho GPU 2GB MX350)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện Transfer Learning & Fine-tuning.")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=(*TRANSFER_MODELS, "all"),
        help="Chọn tên mô hình hoặc 'all' để chạy tuần tự cả 3 mô hình Transfer Learning.",
    )
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    targets = TRANSFER_MODELS if args.model == "all" else (args.model,)
    for model_name in targets:
        run_transfer_training(
            model_name=model_name,
            warmup_epochs=args.warmup_epochs,
            finetune_epochs=args.finetune_epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
            pretrained=not args.no_pretrained,
        )


if __name__ == "__main__":
    main()
