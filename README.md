# Social Media & Productivity Analysis (BTL Machine Learning)

Dự án phân tích ảnh hưởng của mạng xã hội đến mức độ nghiện và năng suất học tập của sinh viên bằng các thuật toán Học máy (Classification & Regression).

##  Project Structure
```bash
.
├── .venv/                   # Virtual environment
├── plots/                   # Thư mục chứa các biểu đồ EDA và kết quả mô hình
├── main.py                  # Mã nguồn chính xử lý dữ liệu và huấn luyện mô hình
├── requirements.txt         # Danh sách các thư viện cần thiết
└── social_media_productivity_6000.csv  # Bộ dữ liệu gốc
```
## Overview Project
Dự án triển khai hai bài toán cốt lõi trong Machine Learning:
### 1. Classification (Bài toán Phân loại)
*Mục tiêu: Dự đoán mức độ nghiện mạng xã hội (addiction_level) theo 3 mức: Low (0), Medium (1), High (2).*

Mô hình:
* Decision Tree Classifier: Cung cấp logic phân loại trực quan.
* Random Forest Classifier: Tối ưu độ chính xác qua cơ chế biểu quyết (Ensemble Learning).

    **Đánh giá: Sử dụng Confusion Matrix và các chỉ số Accuracy, Precision, Recall, F1-Score.**
### 2. Regression (Bài toán Hồi quy)
*Mục tiêu: Dự đoán chính xác điểm năng suất (productivity_score) dựa trên hành vi hằng ngày.*
Mô hình:
* Linear Regression: Mô hình tuyến tính cơ bản (yêu cầu chuẩn hóa dữ liệu - Scaling).
* Decision Tree Regressor: Xử lý các mối quan hệ phi tuyến tính.
* Random Forest Regressor: Mô hình cho kết quả ổn định và chính xác nhất ($R^2 \approx 0.84$).
**Đánh giá: Sử dụng các chỉ số sai số MAE, RMSE và hệ số xác định R2 Score.**

## Key Insights from Data (EDA)
- **Correlation**: Phát hiện mối tương quan nghịch mạnh mẽ giữa thời gian sử dụng mạng xã hội và điểm năng suất.
- **Feature Importance**: Cả hai bài toán đều chỉ ra rằng social_media_hours và focus_score là hai biến có tác động lớn nhất đến kết quả đầu ra.
- **Visualization**: Toàn bộ kết quả trực quan (Scatter Plot, Box Plot, Heatmap) được xuất tự động ra thư mục /plots dưới dạng file ảnh định dạng .png.
  
## Installation & Setup
- Khởi tạo môi trường ảo:
```bash
python -m venv .venv
.venv\Scripts\activate  # Đối với Windows
```
- Cài đặt thư viện:
```bash
pip install -r requirements.txt
```
- chạy code:
```bash
python main.py
```

- để chạy trong deeper_test:
```bash
cd .\deeper_test\src
python model_....
```