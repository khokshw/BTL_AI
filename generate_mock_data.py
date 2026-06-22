import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter
import random

def create_synthetic_xray(is_pneumonia=False, size=(128, 128)):
    """
    Tạo ra ảnh chụp X-quang ngực giả lập có độ chân thực cao:
    - Nền đen, lồng ngực bầu dục màu xám.
    - Hai lá phổi đối xứng màu tối (chứa khí).
    - Bóng tim ở giữa phổi trái màu sáng xám.
    - Các xương sườn ngang mờ màu sáng xám.
    - Đối với VIÊM PHỔI (Pneumonia): Tích hợp thêm các đám mờ thâm nhiễm (opacity) không đều.
    """
    # 1. Khởi tạo ảnh đen làm nền
    img = Image.new("L", size, 0)
    draw = ImageDraw.Draw(img)
    w, h = size
    
    # 2. Vẽ lồng ngực (Chest cavity - hình Elip xám)
    draw.ellipse([w*0.1, h*0.05, w*0.9, h*0.95], fill=40)
    
    # 3. Vẽ xương sống ở giữa (dải dọc xám nhạt)
    draw.rectangle([w*0.46, h*0.05, w*0.54, h*0.95], fill=120)
    
    # 4. Vẽ hai khoang phổi (Lungs - hình bầu dục sẫm màu chứa khí)
    # Phổi trái
    draw.ellipse([w*0.18, h*0.15, w*0.44, h*0.8], fill=15)
    # Phổi phải
    draw.ellipse([w*0.56, h*0.15, w*0.82, h*0.8], fill=15)
    
    # 5. Vẽ bóng tim (Heart shadow - hình bầu dục sáng đè lên phổi trái và giữa)
    draw.ellipse([w*0.38, h*0.4, w*0.55, h*0.75], fill=90)
    
    # 6. Vẽ xương sườn (Ribs - các nét cong ngang mỏng màu sáng)
    for y in range(int(h*0.2), int(h*0.8), int(h*0.1)):
        # Sườn trái
        draw.arc([w*0.12, y - int(h*0.05), w*0.48, y + int(h*0.05)], 180, 360, fill=80, width=2)
        # Sườn phải
        draw.arc([w*0.52, y - int(h*0.05), w*0.88, y + int(h*0.05)], 180, 360, fill=80, width=2)
        
    # 7. Thêm phần thâm nhiễm đặc trưng viêm phổi (Pneumonia patches)
    if is_pneumonia:
        # Chọn ngẫu nhiên phổi trái, phải hoặc cả hai để tạo đám mờ viêm nhiễm
        side = random.choice(["left", "right", "both"])
        
        # Hàm vẽ đám mờ
        def draw_patch(cx, cy, r_min=12, r_max=22):
            r = random.randint(r_min, r_max)
            # Vẽ hình tròn mờ đục xám nhạt
            draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=random.randint(110, 180))
            
        if side in ["left", "both"]:
            # Vẽ vào khoảng phổi trái (tránh bóng tim một chút)
            draw_patch(random.randint(int(w*0.22), int(w*0.35)), random.randint(int(h*0.25), int(h*0.6)))
        if side in ["right", "both"]:
            # Vẽ vào khoảng phổi phải
            draw_patch(random.randint(int(w*0.62), int(w*0.78)), random.randint(int(h*0.25), int(h*0.6)))
            
    # 8. Làm mịn ảnh bằng Gaussian Blur để hòa trộn các chi tiết tự nhiên hơn
    img = img.filter(ImageFilter.GaussianBlur(radius=2))
    
    # 9. Thêm nhiễu hạt y khoa (noise) để trông giống ảnh chụp X-quang thực tế
    arr = np.array(img, dtype=np.int16)
    noise = np.random.normal(0, 5, arr.shape).astype(np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(arr)

def generate_dataset(base_dir="dataset", train_samples=160, test_samples=40):
    """
    Sinh cấu trúc thư mục dataset hoàn chỉnh cho việc huấn luyện:
    - dataset/train/NORMAL
    - dataset/train/PNEUMONIA
    - dataset/test/NORMAL
    - dataset/test/PNEUMONIA
    """
    categories = ["NORMAL", "PNEUMONIA"]
    splits = {"train": train_samples, "test": test_samples}
    
    print("⏳ Đang khởi tạo bộ dữ liệu ảnh X-quang ngực giả lập...")
    
    for split, count in splits.items():
        for cat in categories:
            dir_path = os.path.join(base_dir, split, cat)
            os.makedirs(dir_path, exist_ok=True)
            
            is_pneumonia = (cat == "PNEUMONIA")
            for i in range(count):
                img = create_synthetic_xray(is_pneumonia=is_pneumonia)
                file_name = f"{split}_{cat.lower()}_{i+1:03d}.jpeg"
                img.save(os.path.join(dir_path, file_name))
                
    print(f"✅ Đã tạo thành công bộ dữ liệu giả lập tại thư mục: '{base_dir}/'")
    print(f"   - Huấn luyện (Train): {train_samples * 2} ảnh ({train_samples} NORMAL, {train_samples} PNEUMONIA)")
    print(f"   - Đánh giá (Test): {test_samples * 2} ảnh ({test_samples} NORMAL, {test_samples} PNEUMONIA)")

if __name__ == "__main__":
    generate_dataset()
