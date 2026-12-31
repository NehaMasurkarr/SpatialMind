"""Command line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from spatialmind.detection.detectors import DEFAULT_LABELS, parse_labels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spatialmind", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    models = argparse.ArgumentParser(add_help=False)
    models.add_argument("--device", choices=["cuda", "mps", "cpu"])
    models.add_argument("--no-vlm", action="store_true", help="plan questions with keyword rules")
    models.add_argument("--rtdetr", type=Path, help="use a fine-tuned RT-DETR checkpoint folder")
    models.add_argument("--calibration", type=Path, help="JSON file from the calibrate command")

    analyze = commands.add_parser("analyze", parents=[models], help="analyze one photo")
    analyze.add_argument("photo", type=Path)
    analyze.add_argument("--ask", action="append", default=[], metavar="QUESTION")
    analyze.add_argument("--labels", default=",".join(DEFAULT_LABELS))
    analyze.add_argument("--output", type=Path, default=Path("outputs"))

    app = commands.add_parser("app", parents=[models], help="open the 3D web app")
    app.add_argument("--port", type=int, default=7860)

    calibrate = commands.add_parser("calibrate", help="calibrate a camera from checkerboard photos")
    calibrate.add_argument("photos", type=Path, nargs="+")
    calibrate.add_argument("--corners", type=int, nargs=2, default=(9, 6), metavar=("COLS", "ROWS"))
    calibrate.add_argument("--square-mm", type=float, required=True)
    calibrate.add_argument("--output", type=Path, default=Path("outputs/calibration.json"))
    return parser


def run_calibration(args: argparse.Namespace) -> None:
    from spatialmind.reconstruction.camera import calibrate_from_checkerboard, save_calibration

    camera, distortion, error = calibrate_from_checkerboard(
        args.photos, tuple(args.corners), args.square_mm / 1000
    )
    save_calibration(args.output, camera, distortion)
    print(f"Reprojection error: {error:.3f} px (below 1 is good). Saved {args.output}")


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "calibrate":
        run_calibration(args)
        return

    from spatialmind.multimodal.agent import SpatialAgent
    from spatialmind.pipeline import SpatialPipeline

    pipeline = SpatialPipeline.from_pretrained(args.device, args.rtdetr)
    needs_vlm = not args.no_vlm and (args.command == "app" or args.ask)
    vlm = None
    if needs_vlm:
        from spatialmind.multimodal.vlm import QwenVL

        vlm = QwenVL.from_pretrained(device=args.device)
    agent = SpatialAgent(vlm)

    if args.command == "app":
        from spatialmind.deployment.app import launch

        launch(pipeline, agent, args.calibration, args.port)
        return

    from spatialmind.reconstruction.camera import load_calibration
    from spatialmind.reconstruction.pointcloud import save_scene_cloud
    from spatialmind.spatial_reasoning.geometry import camera_distance
    from spatialmind.visualization import draw_depth, draw_objects

    intrinsics, distortion = load_calibration(args.calibration) if args.calibration else (None, [])
    with Image.open(args.photo) as photo:
        scene = pipeline.run(photo, parse_labels(args.labels), intrinsics, distortion)
    args.output.mkdir(parents=True, exist_ok=True)
    draw_objects(scene).save(args.output / f"{args.photo.stem}_objects.png")
    draw_depth(scene).save(args.output / f"{args.photo.stem}_depth.png")
    save_scene_cloud(
        args.output / f"{args.photo.stem}.ply", scene.image, scene.depth, scene.intrinsics
    )
    print(f"Found {len(scene.objects)} objects in {sum(scene.timings.values()):.1f} s.")
    if scene.intrinsics_source == "assumed phone lens":
        print("This photo has no lens details, so distances assume a typical phone camera.")
    for item in scene.objects:
        print(f"  {item.object_id:<18} {camera_distance(item):.2f} m from camera")
    for question in args.ask:
        print(f"\nQ: {question}\nA: {agent.ask(scene, question).text}")
    print(f"\nSaved results in {args.output}/")


if __name__ == "__main__":
    main()
