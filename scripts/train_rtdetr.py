#!/usr/bin/env python3
"""Fine-tune RT-DETR on SUN RGB-D and report test mAP before and after."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoImageProcessor, RTDetrForObjectDetection

from spatialmind.data.loaders import ManifestLoader
from spatialmind.device import select_device
from spatialmind.training.rtdetr import (
    CLASSES,
    RTDETR_MODEL,
    TrainConfig,
    build_examples,
    evaluate,
    split_validation,
    train,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--model", default=RTDETR_MODEL)
    parser.add_argument("--output", type=Path, default=Path("outputs/rtdetr"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="use fewer images for a quick check")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    args = parser.parse_args()

    prepared = args.root / "prepared" / "sun_rgbd"
    train_samples, val_samples = split_validation(list(ManifestLoader(prepared, "train")))
    training = build_examples(train_samples)
    validation = build_examples(val_samples)
    testing = build_examples(ManifestLoader(prepared, "test"))
    if args.limit:
        training = training[: args.limit]
        validation = validation[: args.limit]
        testing = testing[: args.limit]
    if not training or not validation or not testing:
        raise SystemExit("Missing labeled images. Run scripts/prepare_sun_rgbd.py first.")
    print(f"{len(training)} train, {len(validation)} validation, {len(testing)} test images")

    device = select_device(args.device)
    processor = AutoImageProcessor.from_pretrained(args.model)
    baseline = RTDetrForObjectDetection.from_pretrained(args.model).to(device)
    before = evaluate(baseline, processor, testing, device, args.batch_size)
    print(f"Before fine-tuning: mAP {before['map']:.3f}")
    del baseline

    model = RTDetrForObjectDetection.from_pretrained(
        args.model,
        id2label=dict(enumerate(CLASSES)),
        label2id={name: index for index, name in enumerate(CLASSES)},
        ignore_mismatched_sizes=True,
    )
    config = TrainConfig(
        args.output, epochs=args.epochs, batch_size=args.batch_size, workers=args.workers
    )
    checkpoint = train(model, processor, training, validation, device, config)

    best = RTDetrForObjectDetection.from_pretrained(checkpoint).to(device)
    after = evaluate(best, processor, testing, device, args.batch_size)
    report = {
        "model": args.model,
        "classes": list(CLASSES),
        "images": {"train": len(training), "val": len(validation), "test": len(testing)},
        "before": before,
        "after": after,
        "history": config.history,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"After fine-tuning: mAP {after['map']:.3f} (before: {before['map']:.3f})")
    print(f"Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
