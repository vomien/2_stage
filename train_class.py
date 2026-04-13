import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import copy
import config
import datetime
from sklearn.metrics import precision_recall_fscore_support

def train_resnet_classification():
    #1. Cau hinh duong dan va tham so

    data_dir = os.path.join(config.project_root, "dataset", "classification_aug_species")
    batch_size = 32
    epochs = 20
    lr = 0.001
    num_classes = 4

    print(f"Đang sử dụng thiết bị: {config.device}")

    #2. Tiền xu ly dữ liệu
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }

    #3. Load dữ liệu
    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
        for x in ['train', 'val']
    }

    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size = batch_size, shuffle = True if x == 'train' else False, num_workers = 2)
        for x in ['train', 'val']
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes

    print(f"class names: {class_names}")
    print(f"Số lượng ảnh Train: {dataset_sizes['train']} | Val: {dataset_sizes['val']}")

    #4. Khoi tao model ResNet18
    # Tai trong so pre-trained
    model = models.resnet18(weights = models.ResNet18_Weights.IMAGENET1K_V1)

    # Đóng băng các lớp ban đầu của ResNet18
    for param in model.parameters():
        param.requires_grad = False
    
    # Thay thế lớp fully connected cuối cùng để phù hợp với số lớp của bài toán
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, num_classes)
    )

    model = model.to(config.device)

    #5. Định nghĩa loss function và optimizer
    from collections import Counter

    #Dem so luong anh cua tung class trong tap train
    class_counts = Counter(image_datasets['train'].targets)
    counts = [class_counts[i] for i in range(num_classes)]
    total_count = sum(counts)

    #tinh toan trong so: Class it anh hon se duoc tang trong so de mo hieu hon khi tinh loss
    class_weights = [total_count / count for count in counts]
    print(f"\nTrong so cua tung class: {class_weights}")

    class_weights_tensor = torch.FloatTensor(class_weights).to(config.device)

    criterion = nn.CrossEntropyLoss(weight = class_weights_tensor)
    #Chỉ update tham số của lớp fully connected cuối cùng
    optimizer = optim.Adam(model.fc.parameters(), lr = lr)

    #6. Vòng lặp huấn luyện
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    print("\nBắt đầu huấn luyện stage 2 cho bài toán phân loại ký sinh trùng...")

    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        print("-" * 10)

        # Mỗi epoch có giai đoạn train và val
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
            
            running_loss = 0.0
            running_corrects = 0

            all_preds = []
            all_labels = []

            # Lặp qua dữ liệu
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(config.device)
                labels = labels.to(config.device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                # Lưu lại dự đoán và nhãn thực tế
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            # Tính Precision, Recall, F1 (Dùng macro để công bằng cho các class hiếm)
            precision, recall, f1, _ = precision_recall_fscore_support(
                all_labels, all_preds, average='macro', zero_division=0
            )

            # In ra màn hình với định dạng cột dễ nhìn
            print(f'[{phase.upper()}] Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f} | F1: {f1:.4f}')

            # Lưu mô hình tốt nhất dựa trên độ chính xác của tập val
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
            
        print()
    
    print(f"Huấn luyện hoàn tất. Độ chính xác tốt nhất trên tập val: {best_acc:.4f}")
    
    #7. Lưu mô hình tốt nhất
    model.load_state_dict(best_model_wts)

    os.makedirs(os.path.join(config.project_root, "runs", "classification"), exist_ok = True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    save_name = f"best_resnet18_classification_{timestamp}.pth"
    save_path = os .path.join(config.project_root, "runs", "classification", save_name)
    torch.save(model.state_dict(), save_path)
    print(f"Mô hình tốt nhất đã được lưu tại: {save_path}")

if __name__ == "__main__":
    train_resnet_classification()