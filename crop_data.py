import os
import cv2
import config

def crop_and_save_species():

    cls_base_dir = os.path.join(config.project_root, "dataset", "classification_aug_species")
    padding = 5  # Số pixel padding xung quanh bounding box

    mapping_dict = {
        '0': 'P_falciparum', '1': 'P_malariae', '2': 'P_ovale', '3': 'P_vivax'
    }

    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(config.split_data_dir, "images", split)
        lbl_dir = os.path.join(config.split_data_dir, "labels", split)

        print(f"\n[DEBUG] Đang tìm ảnh tại thư mục: {img_dir}")
        if not os.path.exists(img_dir):
            print(f"[DEBUG] Thư mục này KHÔNG TỒN TẠI!")
            continue
        
        print(f"Đang xử lý tập [{split.upper()}]...")
        crop_count = 0

        for img_name in os.listdir(img_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            img_path = os.path.join(img_dir, img_name)
            lbl_name = os.path.splitext(img_name)[0] + '.txt'
            lbl_path = os.path.join(lbl_dir, lbl_name)

            if not os.path.exists(lbl_path):
                print(f"[LỖI 1] Không tìm thấy file nhãn gốc: {lbl_path}")
                continue
            
            img = cv2.imread(img_path)
            if img is None:
                print(f"[LỖI 2] OpenCV không thể đọc ảnh: {img_path}")
                continue
            
            h,w, _ = img.shape
            with open(lbl_path, 'r') as f:
                lines = f.readlines()

            if len(lines) == 0:
                print(f"[CẢNH BÁO] File nhãn trống (không có bounding box): {lbl_name}")
            
            for i, line in enumerate(lines):
                parts = line .strip().split()
            #    if len(parts) != 5:
            #        continue
                if len(parts) < 3: 
                    continue
                
                class_id_original = parts[0]

                if class_id_original not in mapping_dict:
                    print(f"Cảnh báo: Class ID '{class_id_original}' không có trong mapping_dict. Bỏ qua.")
                    continue
                
                species_name = mapping_dict[class_id_original]

                coords = list(map(float, parts[1:]))

                if len(coords) == 4: 
                    cx, cy, bw, bh = coords
                    x_center, y_center = cx * w, cy * h
                    box_w, box_h = bw * w, bh * h

                    x1 = int(x_center - box_w/2)
                    y1 = int(y_center - box_h/2)
                    x2 = int(x_center + box_w/2)
                    y2 = int(y_center + box_h/2)

                else:
                    if len(coords) % 2 != 0:
                        print(f"Cảnh báo: Số lượng tọa độ không hợp lệ trong file {lbl_name}. Bỏ qua.")
                        continue
                    
                    xs = coords[0::2] #Lay chi so x
                    ys = coords[1::2]

                    min_x_norm, max_x_norm = min(xs), max(xs)
                    min_y_norm, max_y_norm = min(ys), max(ys)

                    x1 = int(min_x_norm * w)
                    y1 = int(min_y_norm * h)
                    x2 = int(max_x_norm * w)
                    y2 = int(max_y_norm * h)

                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(w, x2 + padding)
                y2 = min(h, y2 + padding)

                if x2 <= x1 or y2 <= y1:
                    print(f"Cảnh báo: Bounding box không hợp lệ cho ảnh {img_name}, class {species_name}. Bỏ qua.")
                    continue
                

                crop_img = img[y1:y2, x1:x2]

                #Luu ảnh đã crop vào thư mục tương ứng
                out_dir = os.path.join(cls_base_dir, split, species_name)
                os.makedirs(out_dir, exist_ok = True)

                out_name = f"{os.path.splitext(img_name)[0]}_crop_{i}.jpg"
                cv2.imwrite(os.path.join(out_dir, out_name), crop_img)
                crop_count += 1

        print(f"Đã hoàn thành việc crop ảnh. Tổng số ảnh đã crop: {crop_count}" )

if __name__ == "__main__":
    print("Bắt đầu quá trình crop ảnh theo từng loài ký sinh trùng...")
    crop_and_save_species()
    print("Quá trình crop ảnh đã hoàn tất. Các ảnh đã được lưu vào thư mục 'dataset/classification_aug_species' theo cấu trúc phân loại.")
