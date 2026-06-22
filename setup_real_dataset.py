import os
import zipfile
import shutil
import sys

def print_banner():
    print("=" * 60)
    print("    CẤU HÌNH BỘ DỮ LIỆU THỰC TẾ KAGGLE - CHEST X-RAY    ")
    print("=" * 60)
    print("Đề tài: Chẩn đoán viêm phổi đa phương tiện (X-quang + Lâm sàng)")
    print("-" * 60)

def search_for_zip():
    # Tìm kiếm các file zip có thể chứa bộ dữ liệu trong thư mục hiện tại
    zip_names = ["chest-xray-pneumonia.zip", "archive.zip", "chest_xray.zip"]
    for name in zip_names:
        if os.path.exists(name):
            return name
    return None

def extract_and_organize(zip_path, target_dir="dataset"):
    print(f"📦 Đang giải nén tập tin '{zip_path}'... Vui lòng đợi...")
    
    temp_extract_dir = "temp_dataset_extracted"
    os.makedirs(temp_extract_dir, exist_ok=True)
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Lấy danh sách file để hiển thị tiến trình cơ bản
            files = zip_ref.namelist()
            total_files = len(files)
            print(f"   -> Tìm thấy {total_files} tập tin trong file ZIP.")
            zip_ref.extractall(temp_extract_dir)
            print("✅ Giải nén hoàn tất!")
    except Exception as e:
        print(f"❌ Lỗi khi giải nén tệp: {e}")
        # Dọn dẹp nếu lỗi
        if os.path.exists(temp_extract_dir):
            shutil.rmtree(temp_extract_dir)
        return False
        
    print("📂 Đang phân tích cấu trúc thư mục giải nén...")
    
    # Tìm thư mục chứa 'chest_xray' hoặc trực tiếp chứa các thư mục 'train', 'test'
    source_root = None
    for root, dirs, files in os.walk(temp_extract_dir):
        if "train" in dirs and "test" in dirs:
            source_root = root
            break
            
    if not source_root:
        print("❌ Không tìm thấy cấu trúc thư mục 'train' và 'test' tiêu chuẩn của Kaggle.")
        shutil.rmtree(temp_extract_dir)
        return False
        
    print(f"📍 Tìm thấy nguồn dữ liệu tại: '{source_root}'")
    
    # Tạo cấu trúc thư mục đích
    os.makedirs(os.path.join(target_dir, "train", "NORMAL"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "train", "PNEUMONIA"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "test", "NORMAL"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "test", "PNEUMONIA"), exist_ok=True)
    
    # Hàm sao chép ảnh từ nguồn sang đích
    def copy_images(src_sub, dest_sub):
        src_path = os.path.join(source_root, src_sub)
        if not os.path.exists(src_path):
            return 0
            
        count = 0
        for cat in ["NORMAL", "PNEUMONIA"]:
            cat_src = os.path.join(src_path, cat)
            cat_dest = os.path.join(target_dir, dest_sub, cat)
            if os.path.exists(cat_src):
                for file in os.listdir(cat_src):
                    if file.lower().endswith(('.jpeg', '.jpg', '.png')):
                        shutil.copy2(os.path.join(cat_src, file), os.path.join(cat_dest, file))
                        count += 1
        return count

    print("⚡ Đang di chuyển dữ liệu vào thư mục dự án...")
    
    # 1. Sao chép ảnh từ train
    train_count = copy_images("train", "train")
    print(f"   - Đã chép {train_count} ảnh vào '{target_dir}/train/'")
    
    # 2. Sao chép ảnh từ test vào test
    test_count = copy_images("test", "test")
    print(f"   - Đã chép {test_count} ảnh vào '{target_dir}/test/'")
    
    # 3. Sao chép thêm ảnh từ val vào test (do tập val của Kaggle chỉ có 16 ảnh, gộp chung để kiểm thử phong phú hơn)
    val_count = copy_images("val", "test")
    if val_count > 0:
        print(f"   - Đã chép thêm {val_count} ảnh từ thư mục 'val' vào '{target_dir}/test/'")

    # Dọn dẹp thư mục tạm
    print("🧹 Đang dọn dẹp thư mục tạm...")
    shutil.rmtree(temp_extract_dir)
    print("✅ Đã dọn dẹp xong!")
    
    print("\n🎉 THIẾT LẬP DATASET THỰC TẾ THÀNH CÔNG!")
    print(f"Tổng số ảnh thực tế đã chuẩn bị: {train_count + test_count + val_count} ảnh.")
    print(f" - Thư mục huấn luyện: '{target_dir}/train'")
    print(f" - Thư mục kiểm thử: '{target_dir}/test'")
    print("-" * 60)
    return True

def main():
    print_banner()
    
    # Bước 1: Kiểm tra xem file zip đã tồn tại chưa
    zip_file = search_for_zip()
    
    if zip_file:
        print(f"🎉 Phát hiện tệp dữ liệu đã tải: '{zip_file}'")
        success = extract_and_organize(zip_file)
        if success:
            print("\n👉 BƯỚC TIẾP THEO:")
            print("Chạy lệnh dưới đây để bắt đầu huấn luyện AI trên tập dữ liệu thực tế:")
            print("  python train.py")
            print("=" * 60)
        else:
            print("❌ Thiết lập thất bại. Vui lòng kiểm tra lại tệp zip của bạn.")
    else:
        print("🔍 Không tìm thấy tệp ZIP dữ liệu của Kaggle trong thư mục dự án.")
        print("\nBạn có 2 cách để cung cấp dữ liệu:")
        print("-" * 60)
        print("HƯỚNG DẪN CÁCH A: Tải thủ công từ Trình duyệt (Dễ dàng nhất)")
        print("  1. Truy cập liên kết: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia")
        print("  2. Nhấp vào nút 'Download' để tải file ZIP về máy tính.")
        print("  3. Di chuyển hoặc sao chép file ZIP đó vào thư mục dự án này:")
        print(f"     Thư mục hiện tại: {os.getcwd()}")
        print("  4. Đổi tên file zip thành: 'chest-xray-pneumonia.zip'")
        print("  5. Chạy lại script này: python setup_real_dataset.py")
        print("-" * 60)
        print("HƯỚNG DẪN CÁCH B: Sử dụng Kaggle API (Lập trình viên)")
        print("  1. Cài đặt thư viện kaggle: pip install kaggle")
        print("  2. Tải file 'kaggle.json' từ tài khoản Kaggle của bạn đặt vào thư mục '~/.kaggle/'")
        print("  3. Chạy lệnh tải tự động:")
        print("     kaggle datasets download -d paultimothymooney/chest-xray-pneumonia")
        print("  4. Chạy lại script này: python setup_real_dataset.py")
        print("-" * 60)
        
if __name__ == "__main__":
    main()
