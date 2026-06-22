import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Sử dụng chế độ không tương tác để vẽ và lưu ảnh không cần màn hình GUI
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from sklearn.manifold import TSNE
import random

# Nhập mô hình và từ điển từ model.py
from model import MultimodalPneumoniaNet, text_to_vector

# Danh sách mẫu ghi chú triệu chứng lâm sàng tương ứng với nhãn để mô hình học tập
NORMAL_TEXTS = [
    "Bệnh nhân khỏe mạnh, phổi trong, không ho, không sốt, lồng ngực di động theo nhịp thở.",
    "Hình ảnh X-quang ngực bình thường, hai phế trường sáng đều, bóng tim không to.",
    "Không phát hiện tổn thương nhu mô phổi, rốn phổi hai bên bình thường, thở đều.",
    "Bệnh nhân khám sức khỏe định kỳ, không khó thở, rì rào phế nang êm dịu.",
    "Lồng ngực cân đối, phổi thông khí tốt, không có tiếng ran ẩm hay ran nổ."
]

PNEUMONIA_TEXTS = [
    "Bệnh nhân sốt cao, ho nhiều có đờm đục, phổi có tiếng ran ẩm phế trường phải.",
    "Khó thở nhiều, đau ngực khi ho, hình ảnh X-quang phổi có vùng mờ thâm nhiễm đáy phổi.",
    "Ho khan kéo dài, sốt cao co giật nhẹ, thông khí phổi kém, rì rào phế nang giảm.",
    "Tổn thương đông đặc thù phổi trái, ho nhiều, phổi có nhiều ran ẩm ran nổ đáy phổi.",
    "Nghi ngờ viêm phổi cấp, bệnh nhân thở gấp, co kéo cơ hô hấp phụ, có dịch phế quản."
]

def get_clinical_text(label):
    """Lấy ngẫu nhiên ghi chú lâm sàng tương ứng với nhãn bệnh lý"""
    if label == 0:  # NORMAL
        return random.choice(NORMAL_TEXTS)
    else:  # PNEUMONIA
        return random.choice(PNEUMONIA_TEXTS)

class ChestXrayMultimodalDataset(Dataset):
    """
    Custom Dataset trong PyTorch:
    Tải đồng thời Ảnh X-quang phổi (chuyển sang grayscale, chuẩn hóa) 
    và văn bản triệu chứng lâm sàng tương ứng.
    """
    def __init__(self, base_dir, split="train", transform=None):
        self.base_dir = os.path.join(base_dir, split)
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # Đọc danh sách ảnh
        for label_idx, cat in enumerate(["NORMAL", "PNEUMONIA"]):
            cat_dir = os.path.join(self.base_dir, cat)
            if not os.path.exists(cat_dir):
                continue
            for file in os.listdir(cat_dir):
                if file.lower().endswith(('.jpeg', '.jpg', '.png')):
                    self.image_paths.append(os.path.join(cat_dir, file))
                    self.labels.append(label_idx)
                    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # 1. Đọc và chuyển đổi ảnh sang Grayscale
        img = Image.open(img_path).convert("L")
        if self.transform:
            img = self.transform(img)
            
        # 2. Sinh và Vector hóa văn bản triệu chứng y khoa tương ứng
        clinical_text = get_clinical_text(label)
        text_vec = text_to_vector(clinical_text)
        
        return img, torch.tensor(text_vec, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def train_model(base_dir="dataset", epochs=15, batch_size=32, lr=0.001):
    """
    Hàm huấn luyện mô hình đa phương tiện và vẽ toàn bộ các biểu đồ khoa học (được phác thảo ở mục VI)
    """
    # 1. Định nghĩa chuẩn hóa ảnh đầu vào và kỹ thuật tăng cường ảnh (Data Augmentation)
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomRotation(15),     # Xoay ảnh ngẫu nhiên tăng cường độ tổng quát
        transforms.RandomHorizontalFlip(), # Lật ảnh ngang ngẫu nhiên
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]) # Chuẩn hóa xám về [-1, 1]
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # Khởi tạo dataset & dataloader
    train_dataset = ChestXrayMultimodalDataset(base_dir, "train", train_transform)
    test_dataset = ChestXrayMultimodalDataset(base_dir, "test", test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"📊 Kích thước dữ liệu huấn luyện: {len(train_dataset)} mẫu")
    print(f"📊 Kích thước dữ liệu đánh giá: {len(test_dataset)} mẫu")
    
    # 2. Khởi tạo mô hình mạng đa phương tiện, hàm loss, tối ưu hóa
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💻 Đang huấn luyện trên thiết bị: {device}")
    
    model = MultimodalPneumoniaNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Lưu giữ lịch sử để vẽ Learning Curves
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    # 3. Vòng lặp huấn luyện chính
    print("\n🚀 Bắt đầu quá trình huấn luyện mô hình học sâu...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for imgs, texts, labels in train_loader:
            imgs, texts, labels = imgs.to(device), texts.to(device), labels.to(device)
            
            # Modality Dropout: Ẩn ngẫu nhiên các phương thức để ép mô hình học độc lập
            masked_texts = texts.clone()
            masked_imgs = imgs.clone()
            
            for i in range(imgs.size(0)):
                r = random.random()
                if r < 0.35:
                    # Ẩn văn bản (đặt về vector 0)
                    masked_texts[i] = 0.0
                elif r < 0.50:
                    # Ẩn hình ảnh (đặt về giá trị nền chuẩn hóa -1.0)
                    masked_imgs[i] = -1.0
            
            optimizer.zero_grad()
            outputs = model(masked_imgs, masked_texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * imgs.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
        epoch_train_loss = running_loss / total
        epoch_train_acc = correct / total
        
        # Đánh giá trên tập test ở cuối mỗi epoch
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for imgs, texts, labels in test_loader:
                imgs, texts, labels = imgs.to(device), texts.to(device), labels.to(device)
                outputs = model(imgs, texts)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * imgs.size(0)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)
                
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        
        print(f"Epoch {epoch+1:02d}/{epochs:02d} | "
              f"Train Loss: {epoch_train_loss:.4f} - Acc: {epoch_train_acc*100:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} - Acc: {epoch_val_acc*100:.2f}%")
        
    print("🏆 Huấn luyện hoàn tất! Lưu trọng số mô hình...")
    # Lưu trọng số mô hình
    os.makedirs("weights", exist_ok=True)
    torch.save(model.state_dict(), "weights/pneumonia_model.pth")
    print("💾 Trọng số mô hình đã được lưu tại: 'weights/pneumonia_model.pth'")
    
    # 4. TIẾN HÀNH ĐÁNH GIÁ CHUYÊN SÂU & VẼ BIỂU ĐỒ (MỤC VI)
    print("\n📈 Đang tiến hành phân tích thực nghiệm và vẽ biểu đồ hiệu năng...")
    os.makedirs("static/images", exist_ok=True)
    
    # Cấu hình màu sắc sang trọng cho biểu đồ
    sns.set_theme(style="darkgrid")
    
    # A. Vẽ Learning Curves (Đường cong học tập)
    plt.figure(figsize=(12, 5))
    
    # Cột Loss
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs+1), history["train_loss"], label="Train Loss", color="#ff7675", linewidth=2.5)
    plt.plot(range(1, epochs+1), history["val_loss"], label="Val Loss", color="#0984e3", linewidth=2.5)
    plt.title("Đường cong tổn thất (Training & Validation Loss)", fontsize=12, fontweight='bold', pad=10)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    
    # Cột Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs+1), history["train_acc"], label="Train Acc", color="#2ecc71", linewidth=2.5)
    plt.plot(range(1, epochs+1), history["val_acc"], label="Val Acc", color="#e74c3c", linewidth=2.5)
    plt.title("Đường cong độ chính xác (Accuracy Curves)", fontsize=12, fontweight='bold', pad=10)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("static/images/training_curves.png", dpi=150)
    plt.close()
    
    # Thu thập tất cả dự đoán trên tập Test
    all_preds = []
    all_probs = []
    all_labels = []
    all_features = []  # Phục vụ vẽ t-SNE
    
    model.eval()
    with torch.no_grad():
        for imgs, texts, labels in test_loader:
            imgs, texts, labels = imgs.to(device), texts.to(device), labels.to(device)
            outputs = model(imgs, texts)
            probs = torch.softmax(outputs, dim=1)[:, 1] # Xác suất bị viêm phổi (Lớp 1)
            _, predicted = torch.max(outputs, 1)
            
            # Trích xuất đặc trưng fusion trước lớp phân loại để vẽ t-SNE
            img_feats = model.image_model.forward_features(imgs)
            img_feats = img_feats.view(-1, 128 * 8 * 8)
            img_feat_vec = torch.relu(model.image_model.fc1(img_feats))
            text_feat_vec = model.text_fc(texts)
            fused_vector = torch.cat((img_feat_vec, text_feat_vec), dim=1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_features.extend(fused_vector.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_features = np.array(all_features)
    
    # B. Vẽ Ma trận nhầm lẫn (Confusion Matrix)
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=["NORMAL (Khỏe)", "PNEUMONIA (Viêm)"],
                yticklabels=["NORMAL (Khỏe)", "PNEUMONIA (Viêm)"],
                cbar=False, annot_kws={"size": 14, "weight": "bold"})
    plt.title("Ma trận nhầm lẫn (Confusion Matrix)", fontsize=12, fontweight='bold', pad=15)
    plt.xlabel("Nhãn dự đoán từ mô hình (Predicted)", labelpad=10)
    plt.ylabel("Nhãn thực tế lâm sàng (True)", labelpad=10)
    plt.tight_layout()
    plt.savefig("static/images/confusion_matrix.png", dpi=150)
    plt.close()
    
    # C. Vẽ Đường cong ROC và tính AUC (ROC-AUC Curve)
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='#9b59b6', lw=3, label=f'Mô hình đề xuất (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='#95a5a6', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tỷ lệ Dương tính giả (False Positive Rate)')
    plt.ylabel('Tỷ lệ Dương tính thật (True Positive Rate)')
    plt.title('Đường cong ROC đánh giá hiệu năng (ROC Curve)', fontsize=12, fontweight='bold', pad=15)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("static/images/roc_curve.png", dpi=150)
    plt.close()
    
    # D. Vẽ Biểu đồ t-SNE Trực quan không gian đặc trưng phẳng (t-SNE Plot)
    print("⌛ Đang xử lý không gian đặc trưng đa chiều bằng t-SNE...")
    # Giảm chiều đặc trưng fusion từ 256 chiều xuống 2 chiều phẳng
    tsne = TSNE(n_components=2, perplexity=min(30, len(all_labels)-1), random_state=42)
    features_2d = tsne.fit_transform(all_features)
    
    plt.figure(figsize=(7, 6))
    colors = ['#2ecc71', '#e74c3c']
    labels_name = ["NORMAL (Khỏe mạnh)", "PNEUMONIA (Viêm phổi)"]
    
    for class_idx in [0, 1]:
        indices = np.where(all_labels == class_idx)
        plt.scatter(features_2d[indices, 0], features_2d[indices, 1], 
                    c=colors[class_idx], label=labels_name[class_idx],
                    alpha=0.8, edgecolors='none', s=50)
                    
    plt.title("Biểu đồ không gian đặc trưng phẳng t-SNE", fontsize=12, fontweight='bold', pad=15)
    plt.xlabel("Trục tọa độ đặc trưng t-SNE 1")
    plt.ylabel("Trục tọa độ đặc trưng t-SNE 2")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig("static/images/tsne_plot.png", dpi=150)
    plt.close()
    
    # In ra báo cáo phân loại chi tiết ở terminal
    print("\n📋 BÁO CÁO ĐÁNH GIÁ HIỆU NĂNG CHI TIẾT:")
    report = classification_report(all_labels, all_preds, target_names=["NORMAL", "PNEUMONIA"])
    print(report)
    
    # Lưu báo cáo vào file text để web app đọc và hiển thị
    with open("static/images/classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
        
    print("📊 Tất cả biểu đồ thực nghiệm đánh giá đã được tạo và lưu thành công!")

if __name__ == "__main__":
    train_model(epochs=8)
