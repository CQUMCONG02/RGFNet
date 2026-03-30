from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_YAML = Path("/home/ubuntu/MCONG/datasets/DroneVehicle_yolo/data.yaml")
MODEL_CFG = ROOT / "ultralytics/cfg/mamba_end_obb/yolov8s_MBVSS2x3_add_malign_refrgb_new.yaml"
PRETRAINED_WEIGHTS = ROOT / "yolov8s-obb.pt"
RUN_NAME = "DV_MBVSS2x3_add_malign_refrgb"


model = YOLO(str(MODEL_CFG)).load(str(PRETRAINED_WEIGHTS))
# build from YAML and transfer weights   通过模型配置和预训练模型将预训练模型权重转到模型上

# Train the model
results = model.train(
    data=str(DATA_YAML),
    epochs=150,
    imgsz=640,
    device=0,
    batch=8,
    name=RUN_NAME,
)


# 开始训练，当前数据集 yaml 指向 DroneVehicle_yolo，
# 其中主图使用 images/{split}，辅助模态使用 image/{split}。
