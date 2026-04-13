import os
import shutil
from sklearn.model_selection import train_test_split
import config

def setup_directories():
    # Tạo các thư mục cần thiết cho dữ liệu đã chia
    dirs = [
        os.path.join(config.split_data_dir, "images", "train"),
        os.path.join(config.split_data_dir, "images", "val"),
        os.path.join(config.split_data_dir, "images", "test"),
        os.path.join(config.split_data_dir, "labels", "train"),
        os.path.join(config.split_data_dir, "labels", "val"),
        os.path.join(config.split_data_dir, "labels", "test"),
    ]
    for dir in dirs:
        os.makedirs(dir, exist_ok = True)
    return dirs

def copy_and_split_data(train_img_dir, val_img_dir, test_img_dir, train_label_dir, val_label_dir, test_label_dir):
    """Chia dữ liệu train/val và copy sang thư mục mới"""
    if not os.path.exists(config.raw_images_dir) or not os.path.exists(config.raw_labels_dir):
        raise FileNotFounndError("Khong tim thay du lieu goc tai {config.raw_data_dir}")
    
    image_files = [f for f in os.listdir(config.raw_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    train_val_files, test_files = train_test_split(image_files, test_size = 0.2, random_state = 42)
    train_files, val_files = train_test_split(train_val_files, test_size = 0.25, random_state = 42)

    def _copy_files(files, dst_img, dst_label):
        for img_file in files:
            shutil.copy(os.path.join(config.raw_images_dir, img_file), os.path.join(dst_img, img_file))
            label_file = os.path.splitext(img_file)[0] + ".txt"
            shutil.copy(os.path.join(config.raw_labels_dir, label_file), os.path.join(dst_label, label_file))
    
    _copy_files(train_files, train_img_dir, train_label_dir)
    _copy_files(val_files, val_img_dir, val_label_dir)
    _copy_files(test_files, test_img_dir, test_label_dir)

    return len(train_files), len(val_files), len(test_files)

def convert_to_single_class(*label_dirs):
    """Đổi toàn bộ class ID về 0 (bài toán nhận diện duy nhất 1 lớp: ký sinh trùng)"""
    for label_dir in label_dirs:
        for label_file in os.listdir(label_dir):
            file_path = os.path.join(label_dir, label_file)
            with open(file_path, 'r') as f:
                lines = [line for line in f if line.strip()]
            
            new_lines = ["0" + line[1:] for line in lines]

            with open(file_path, 'w') as f:
                f.writelines(new_lines)

def create_yaml_file():
    """Tạo file data.yaml cho YOLOv8"""
    yaml_content = f"""train: {os.path.join(config.split_data_dir, "images", "train")}
val: {os.path.join(config.split_data_dir, "images", "val")}
test: {os.path.join(config.split_data_dir, "images", "test")}
nc: 1
names: ['parasite']
"""
    with open(config.yaml_path, 'w') as f:
        f.write(yaml_content)

if __name__ == "__main__":
    print(f"Bat dau xu ly du lieu tu {config.raw_data_dir}")
    train_img_dir, val_img_dir, test_img_dir, train_label_dir, val_label_dir, test_label_dir = setup_directories()

    print("Dang chia du lieu va copy sang thu muc moi...")
    num_train, num_val, num_test = copy_and_split_data(train_img_dir, val_img_dir, test_img_dir, train_label_dir, val_label_dir, test_label_dir)

    print("Dang chuyen doi class ID ve 0...")
    convert_to_single_class(train_label_dir, val_label_dir, test_label_dir)

    print("Dang tao file data.yaml...")
    create_yaml_file()

    print(f"Hoan thanh! Tong so anh: {num_train + num_val + num_test} (train: {num_train}, val: {num_val}, test: {num_test})")
    print(f"Du lieu da duoc luu tai {config.split_data_dir} va file yaml tai {config.yaml_path}")
