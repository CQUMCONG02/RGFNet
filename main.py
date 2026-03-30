from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
RUN_NAME = "DV_MBVSS2x3_add_malign_refrgb"
BEST_WEIGHTS = ROOT / "runs/obb" / RUN_NAME / "weights/best.pt"
PREDICT_SOURCE = Path("/home/ubuntu/MCONG/datasets/DroneVehicle_yolo/images/test")


if __name__ == "__main__":
    # model = YOLO("ultralytics/cfg/models/v8/yolov8.yaml")
    # model.train(data="/home/ubuntu/MCONG/datasets/DroneVehicle_yolo/data.yaml")

    model = YOLO(str(BEST_WEIGHTS))
    model.predict(source=str(PREDICT_SOURCE), save=True)
