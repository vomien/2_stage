import os
import torch

# Lấy đường dẫn tuyệt đối của thư mục project
project_root = os.path.abspath(os.path.dirname(__file__))

# cấu hình đường dẫn dữ liệu
raw_data_dir = os.path.join(project_root, "dataset", "aug_data")
raw_images_dir = os.path.join(raw_data_dir, "images")
raw_labels_dir = os.path.join(raw_data_dir, "labels")

# cấu hình đường dẫn data sau khi chia
split_data_dir = os.path.join(project_root, "dataset", "split_aug_data")
yaml_path = os.path.join(split_data_dir, "data.yaml")

#cau hinh huan luyen
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_name = "yolov8s"
epochs = 100
imgsz = 640
batch_size = 16
