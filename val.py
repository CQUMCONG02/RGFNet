from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_YAML = Path("/home/ubuntu/MCONG/datasets/DroneVehicle_yolo/data.yaml")
RUN_NAME = "DV_MBVSS2x3_add_malign_refrgb"
BEST_WEIGHTS = ROOT / "runs/obb" / RUN_NAME / "weights/best.pt"


# Load a model
model = YOLO(str(BEST_WEIGHTS))

# Validate with the actual DroneVehicle_yolo dataset layout
metrics = model.val(
    data=str(DATA_YAML),
    imgsz=640,
    batch=8,
    conf=0.05,
    iou=0.5,
    device=0,
    name=RUN_NAME,
    project="runs/val",
)

print("\n" + f"MAP50: {metrics.box.map50:.3f}   " f"MAP75: {metrics.box.map75:.3f}   " f"MAP: {metrics.box.map:.3f}" + "\n")
