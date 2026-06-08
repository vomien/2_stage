import os
from ultralytics import YOLO
import config

def evaluate_on_test_set():
    # 1. Tìm file trọng số (weights) tốt nhất mà mô hình vừa train xong
    weights_path = os.path.join(config.project_root, "runs", 
                               f"{config.model_name}_parasite_stage1", "weights", "best.pt")
    
    if not os.path.exists(weights_path):
        print(f"Lỗi: Không tìm thấy file trọng số tại {weights_path}")
        print("Bạn cần chạy file train.py xong mới có thể test được!")
        return

    print(f"Đang tải mô hình tốt nhất từ: {weights_path}")
    model = YOLO(weights_path)

    # 2. Chạy đánh giá trên tập Test
    print("\nBắt đầu chạy kiểm thử trên tập TEST...")
    
    # Hàm val() với tham số split='test' sẽ tự động tìm đường dẫn 'test' trong file data.yaml
    metrics = model.val(
        data=config.yaml_path,
        split='test',    # Quan trọng: Trỏ vào tập test
        device=config.device,
        conf=0.25,       # Chỉ tính các dự đoán có độ tự tin > 25%
        iou=0.45,        # Ngưỡng đè lấn (Intersection over Union)
        batch=config.batch_size
    )

    # 3. In ra các chỉ số quan trọng
    print("\n" + "="*50)
    print(" KẾT QUẢ TRÊN TẬP KIỂM THỬ (TEST SET) ")
    print("="*50)
    
    # Box metrics
    print(f"Số lượng nhãn đã test:   {metrics.box.nc}")
    print(f"Độ chính xác (Precision): {metrics.box.map50:.4f}")
    print(f"mAP@50 (Chỉ số tổng hợp): {metrics.box.map50:.4f}")
    print(f"mAP@50-95 (Chỉ số khắt khe): {metrics.box.map:.4f}")
    
    # Handle array-based metrics (Precision and Recall)
    if hasattr(metrics.box.p, '__iter__'):
        print(f"Precision thực tế:        {metrics.box.p[0]:.4f}")
        print(f"Recall (Độ phủ):          {metrics.box.r[0]:.4f}")
    else:
        print(f"Precision thực tế:        {metrics.box.p:.4f}")
        print(f"Recall (Độ phủ):          {metrics.box.r:.4f}")
        
    print("="*50)
    print(f"Chi tiết biểu đồ đánh giá đã được tự động lưu vào thư mục: {metrics.save_dir}")

if __name__ == '__main__':
    evaluate_on_test_set()