import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

# Từ điển thuật ngữ lâm sàng tiếng Việt để mô phỏng PhoBERT nhúng văn bản
CLINICAL_VOCAB = [
    "bình thường", "phổi trong", "không ho", "không sốt", "khỏe mạnh", "thở đều",
    "ho", "sốt", "khó thở", "ran ẩm", "ran nổ", "mờ", "đục", "dịch",
    "đau ngực", "phế quản", "tổn thương", "thâm nhiễm", "viêm", "phổi",
    "ho khan", "sốt cao", "co kéo", "rì rào phế nang", "thông khí kém"
]

def text_to_vector(text):
    """
    Tiền xử lý cơ bản văn bản lâm sàng và chuyển đổi sang dạng multi-hot vector (Bag-of-Words)
    để làm đầu vào cho nhánh văn bản trong mô hình đa phương tiện.
    """
    if not text or not isinstance(text, str):
        return np.zeros(len(CLINICAL_VOCAB), dtype=np.float32)
    
    text = text.lower()
    vec = np.zeros(len(CLINICAL_VOCAB), dtype=np.float32)
    for i, word in enumerate(CLINICAL_VOCAB):
        if word in text:
            vec[i] = 1.0
    return vec

class PneumoniaCNN(nn.Module):
    """
    Mạng CNN 2D tùy chỉnh, tối ưu hóa để trích xuất đặc trưng từ ảnh X-quang ngực (128x128)
    như phác thảo trên bảng nghiên cứu (2D CNN).
    """
    def __init__(self):
        super(PneumoniaCNN, self).__init__()
        # Khối Conv 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # Khối Conv 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # Khối Conv 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        # Khối Conv 4 (lớp chóp để trích xuất đặc trưng sâu trước khi Pooling)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        
        # Flatten size: Image 128x128 -> /2 -> 64 -> /2 -> 32 -> /2 -> 16 -> /2 -> 8
        # Với 4 lần Pooling, kích thước giảm từ 128x128 xuống 8x8
        self.fc1 = nn.Linear(128 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 2)  # 2 lớp: NORMAL (0) và PNEUMONIA (1)

    def forward_features(self, x):
        """Trích xuất bản đồ đặc trưng lớp convolution cuối cùng (phục vụ Grad-CAM)"""
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = x.view(-1, 128 * 8 * 8)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class MultimodalPneumoniaNet(nn.Module):
    """
    Mạng Nơ-ron Đa Phương Tiện (Multimodal Fusion Network):
    Kết hợp giữa Vector Ảnh (từ PneumoniaCNN) và Vector Chữ (từ lớp nhúng văn bản triệu chứng PhoBERT)
    Đúng theo sơ đồ lai ghép Vector + Vector -> FC -> Nhận dạng trên bảng nghiên cứu!
    """
    def __init__(self):
        super(MultimodalPneumoniaNet, self).__init__()
        # Nhánh xử lý ảnh X-quang
        self.image_model = PneumoniaCNN()
        
        # Nhánh xử lý văn bản triệu chứng lâm sàng (Vocabulary size -> Feature vector 128)
        self.text_fc = nn.Sequential(
            nn.Linear(len(CLINICAL_VOCAB), 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Khối kết hợp (Fusion): Ảnh (128) + Chữ (128) = 256
        self.fusion_fc = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)  # Đầu ra: NORMAL vs PNEUMONIA
        )

    def forward(self, img, text_vec):
        # 1. Trích xuất đặc trưng ảnh (trước khi qua FC cuối cùng của mô hình ảnh)
        img_features = self.image_model.forward_features(img)
        img_features = img_features.view(-1, 128 * 8 * 8)
        img_feat = F.relu(self.image_model.fc1(img_features)) # Vector đặc trưng ảnh kích thước 128
        
        # 2. Trích xuất đặc trưng triệu chứng lâm sàng
        text_feat = self.text_fc(text_vec) # Vector đặc trưng văn bản kích thước 128
        
        # 3. Kết hợp hai vector (Concatenation)
        fused = torch.cat((img_feat, text_feat), dim=1) # Kích thước 256
        
        # 4. Dự đoán chung
        out = self.fusion_fc(fused)
        return out


# ==========================================
# THUẬT TOÁN GRAD-CAM TRỰC QUAN HÓA VÙNG VIÊM
# ==========================================
class GradCAM:
    """
    Triển khai Grad-CAM (Gradient-weighted Class Activation Mapping)
    để làm nổi bật các vùng mà mô hình CNN tập trung phân tích trên ảnh X-quang ngực.
    """
    def __init__(self, model):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None
        
        # Đăng ký hook vào lớp conv4 (lớp tích chập cuối cùng của PneumoniaCNN)
        self.target_layer = self.model.image_model.conv4 if hasattr(self.model, 'image_model') else self.model.conv4
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_heatmap(self, img_tensor, text_tensor=None, target_class=1):
        """
        Sinh bản đồ nhiệt cho lớp target_class (mặc định: 1 - Viêm phổi)
        """
        # Forward pass
        if text_tensor is not None:
            output = self.model(img_tensor, text_tensor)
        else:
            output = self.model(img_tensor)
            
        self.model.zero_grad()
        
        # Backward pass cho lớp mục tiêu
        loss = output[0, target_class]
        loss.backward()
        
        # Lấy gradients và activations
        grads = self.gradients[0].cpu().data.numpy()  # [C, H, W]
        acts = self.activations[0].cpu().data.numpy()  # [C, H, W]
        
        # Tính trọng số toàn cục của từng bản đồ kênh (Global Average Pooling trên gradients)
        weights = np.mean(grads, axis=(1, 2))  # [C]
        
        # Nhân trọng số với các bản đồ kích hoạt
        cam = np.zeros(acts.shape[1:], dtype=np.float32)  # [H, W]
        for i, w in enumerate(weights):
            cam += w * acts[i, :, :]
            
        # Áp dụng hàm ReLU (chỉ giữ lại các đặc trưng có ảnh hưởng dương tới lớp mục tiêu)
        cam = np.maximum(cam, 0)
        
        # Chuẩn hóa về [0, 1]
        if np.max(cam) > 0:
            cam = cam / np.max(cam)
            
        # Resize về kích thước ảnh đầu vào (128x128)
        cam = cv2.resize(cam, (128, 128))
        return cam

def overlay_heatmap(img_path, heatmap, alpha=0.4):
    """
    Đè bản đồ nhiệt Grad-CAM lên ảnh gốc X-quang ngực sử dụng thang màu JET.
    """
    # Đọc ảnh gốc dạng RGB
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224)) # Đưa về kích thước hiển thị chuẩn
    
    # Resize bản đồ nhiệt về kích thước ảnh gốc
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    
    # Chuyển đổi bản đồ nhiệt sang định dạng uint8 [0, 255] và áp dụng thang màu JET (đỏ là mạnh, xanh là yếu)
    heatmap_color = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)
    
    # Trộn ảnh gốc và bản đồ nhiệt
    overlayed = cv2.addWeighted(heatmap_color, alpha, img, 1 - alpha, 0)
    return overlayed
