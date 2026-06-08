import os
import shutil
import config

def create_isolated_yolo_dataset():
    print("="*60)
    print(" TẠO BỘ DỮ LIỆU ĐỘC LẬP CHO YOLOV8 (STAGE 1) ")
    print("="*60)

    # Nguồn vào: Bộ dữ liệu 4 class hiện tại của bạn
    src_dir = config.split_data_dir 
    
    # Nguồn ra: Thư mục hoàn toàn mới dành riêng cho YOLO
    dest_dir = os.path.join(config.project_root, "dataset", "yolo_stage1_data")

    total_images = 0

    for split in ['train', 'val', 'test']:
        src_img_dir = os.path.join(src_dir, "images", split)
        src_lbl_dir = os.path.join(src_dir, "labels", split) 
        
        if not os.path.exists(src_img_dir) or not os.path.exists(src_lbl_dir):
            continue

        # Tạo cấu trúc thư mục mới
        dest_img_dir = os.path.join(dest_dir, "images", split)
        dest_lbl_dir = os.path.join(dest_dir, "labels", split)
        os.makedirs(dest_img_dir, exist_ok=True)
        os.makedirs(dest_lbl_dir, exist_ok=True)

        print(f"\n[INFO] Đang xử lý tập {split.upper()}...")
        count = 0

        for img_name in os.listdir(src_img_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            # 1. SAO CHÉP ẢNH
            src_img_path = os.path.join(src_img_dir, img_name)
            dest_img_path = os.path.join(dest_img_dir, img_name)
            shutil.copy2(src_img_path, dest_img_path)

            # 2. CHUYỂN ĐỔI VÀ LƯU NHÃN MỚI
            lbl_name = os.path.splitext(img_name)[0] + '.txt'
            src_lbl_path = os.path.join(src_lbl_dir, lbl_name)
            dest_lbl_path = os.path.join(dest_lbl_dir, lbl_name)

            if os.path.exists(src_lbl_path):
                with open(src_lbl_path, 'r') as f_in, open(dest_lbl_path, 'w') as f_out:
                    for line in f_in:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            # THUẬT TOÁN ÉP KIỂU: Chuyển mọi ID (0,1,2,3) thành 0

                            parts[0] = '0' 

                            f_out.write(' '.join(parts) + '\n')
            count += 1
            total_images += 1
            
        print(f"   -> Đã copy và chuyển đổi {count} mẫu.")

    print(f"\n[THÀNH CÔNG] Đã tạo xong thư mục 'yolo_stage1_data' với {total_images} mẫu!")
    print(f"Đường dẫn bộ dữ liệu mới: {dest_dir}")

if __name__ == "__main__":
    create_isolated_yolo_dataset()