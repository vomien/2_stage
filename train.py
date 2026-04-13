import os
from ultralytics import YOLO
import config

def main():
    print(f"Dang su dung thiet bi: {config.device}")
    print(f"Dang su dung cau hinh data tu: {config.yaml_path}")
    
    model = YOLO(f"{config.model_name}.pt").to(config.device)

    print("\nBat dau huan luyen...")
    results = model.train(
        data = config.yaml_path,
        epochs = config.epochs,
        imgsz = config.imgsz,
        batch = config.batch_size,
        single_cls = True,
        name = f'{config.model_name}_parasite_stage1',
        project = os.path.join(config.project_root, "runs"),
        patience = 15,
        save = True,
        save_period=10,
        device = config.device,
        workers = 4,
        exist_ok=True,
        optimizer = "AdamW",
        lr0 = 0.001,
        augment = True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=45,
        scale=0.2,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.2
    )

if __name__ == "__main__":
    main()