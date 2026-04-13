import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import config

def evaluate_classification_on_test_set():
    #1. Cau hinh duong dan va tham so
    test_dir = os.path.join(config.project_root, "dataset", "classification_aug_species", "test")

    weights_path = os.path.join(config.project_root, "runs", "classification", "best_resnet18_classification_20260412_172427.pth")

    if not os.path.exists(weights_path):
        print(f"Lỗi: Không tìm thấy file trọng số tại {weights_path}")
        return
    
    print(f"Dang su dung thiet bi: {config.device}")

    #2. Tien xu ly du lieu
    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    #3. Load du lieu
    test_dataset = datasets.ImageFolder(test_dir, data_transform)
    test_loader = DataLoader(test_dataset, batch_size = 32, shuffle = False, num_workers = 4)
    class_names = test_dataset.classes

    #4. Khoi tao model va load trong so
    print(f"Đang tải mô hình ResNet18 đã huấn luyện từ: {weights_path}")
    model = models.resnet18(weights = None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, len(class_names))
    )

    model.load_state_dict(torch.load(weights_path, map_location=config.device))
    model = model.to(config.device)
    model.eval()

    #5. Chay du lieu test va thu thap ket qua
    all_preds = []
    all_labels = []

    print("\nDang chay kiem thu tren tap TEST...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(config.device)
            labels = labels.to(config.device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            #Day ket qua tu GPU ve CPU va chuyen sang numpy
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    #6. In bao cao chi so va ve bieu do
    print("\n" + "="*50)
    print(" KẾT QUẢ PHÂN LOẠI TRÊN TẬP KIỂM THỬ (TEST SET) ")
    print("="*50)

    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)

if __name__ == '__main__':
    evaluate_classification_on_test_set()