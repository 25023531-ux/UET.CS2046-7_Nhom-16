# Dự đoán nguy cơ đột quỵ trên dữ liệu mất cân bằng

## 1. Giới thiệu

Đây là dự án học phần **Trí tuệ nhân tạo**, tập trung xây dựng và đánh giá các mô hình học máy cho bài toán dự đoán đột quỵ (`stroke`) trên bộ dữ liệu có phân bố lớp không cân bằng.

Dự án thực hiện so sánh các kỹ thuật xử lý mất cân bằng dữ liệu, tối ưu siêu tham số và ngưỡng phân loại, đồng thời sử dụng SHAP để hỗ trợ giải thích mức độ ảnh hưởng của các đặc trưng đến dự đoán.

> **Lưu ý:** Dự án phục vụ mục đích học tập và nghiên cứu. Kết quả dự đoán không thay thế chẩn đoán hoặc tư vấn của chuyên gia y tế.

## 2. Dữ liệu

Dữ liệu sử dụng là `healthcare-dataset-stroke-data.csv`, gồm **5.110 bản ghi và 12 cột**. Biến mục tiêu là `stroke`:

- `0`: Không ghi nhận đột quỵ.
- `1`: Có ghi nhận đột quỵ.

Các đặc trưng đầu vào gồm thông tin nhân khẩu học và sức khỏe như giới tính, tuổi, tăng huyết áp, bệnh tim, tình trạng hôn nhân, loại công việc, nơi cư trú, mức glucose trung bình, BMI và tình trạng hút thuốc.

Bộ dữ liệu được chia thành tập huấn luyện và tập kiểm tra theo tỷ lệ **80:20**, có phân tầng theo biến mục tiêu (`stratify`) để duy trì tỷ lệ lớp giữa hai tập. Random seed được đặt là `42`.

Nguồn tham khảo bộ dữ liệu: [Stroke Prediction Dataset trên Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

## 3. Quy trình thực hiện

### 3.1. Khám phá và tiền xử lý dữ liệu

- Kiểm tra kích thước dữ liệu, kiểu dữ liệu, giá trị thiếu và phân bố hai lớp.
- Loại bỏ cột định danh `id` khỏi tập đặc trưng.
- Điền giá trị thiếu của `bmi` bằng trung vị.
- Chuẩn hóa các đặc trưng số như `age`, `avg_glucose_level` và `bmi`.
- Mã hóa các biến phân loại bằng One-Hot Encoding.
- Giữ các biến nhị phân như `hypertension` và `heart_disease` dưới dạng số.

Các bước tiền xử lý và bộ lấy mẫu được hỗ trợ bởi `preprocessing.py`.

### 3.2. So sánh mô hình và phương pháp xử lý mất cân bằng

Dự án thử nghiệm ba thuật toán:

- **Logistic Regression (LR)**
- **Random Forest (RF)**
- **XGBoost (XGB)**

Mỗi thuật toán được đánh giá với năm cách xử lý dữ liệu:

- `none`: Không áp dụng kỹ thuật xử lý mất cân bằng.
- `class_weight`: Điều chỉnh trọng số giữa các lớp.
- `smote`: Tạo thêm mẫu cho lớp thiểu số bằng SMOTE.
- `adasyn`: Tạo mẫu tổng hợp bằng ADASYN.
- `undersample`: Giảm số lượng mẫu của lớp đa số.

Tổng cộng có **15 cấu hình** được so sánh. Việc đánh giá sử dụng Repeated Stratified K-Fold với **5 folds và 3 lần lặp** (15 lượt đánh giá cho mỗi cấu hình).

Các chỉ số chính gồm PR-AUC, Recall, Precision và F1-score. PR-AUC được chú trọng do dữ liệu có tỷ lệ lớp dương thấp.

### 3.3. Tối ưu mô hình và xây dựng Ensemble

Sau bước so sánh ban đầu:

- XGBoost được tối ưu siêu tham số với phương pháp `class_weight`.
- Random Forest được tối ưu siêu tham số với phương pháp `undersample`.
- Logistic Regression sử dụng `class_weight='balanced'`.

Ba mô hình trên được kết hợp bằng **Soft Voting Ensemble**. Phương pháp này lấy trung bình xác suất dự đoán của các mô hình thành viên để tạo xác suất dự đoán tổng hợp.

### 3.4. Tối ưu ngưỡng quyết định

Thay vì chỉ sử dụng ngưỡng mặc định `0.5`, dự án khảo sát các ngưỡng dự đoán theo các mức phạt bỏ sót ca đột quỵ so với báo động nhầm: **5:1, 10:1 và 20:1**. Cách tiếp cận này giúp xem xét sự đánh đổi giữa Recall và Precision theo mức độ ưu tiên phát hiện lớp đột quỵ.

Trong phần đánh giá tập test của notebook, ngưỡng chính cho mức phạt **10:1** là `0.54`; các ngưỡng được đối chiếu gồm `0.79` (5:1), `0.47` (20:1) và `0.50` (mặc định).

### 3.5. Giải thích mô hình bằng SHAP

SHAP được sử dụng với `TreeExplainer` trên thành phần XGBoost của mô hình Ensemble để phân tích mức độ đóng góp của các đặc trưng vào dự đoán. Notebook tạo biểu đồ SHAP dạng thanh (`fig_shap_bar.png`) và biểu đồ beeswarm (`fig_shap_beeswarm.png`).

## 4. Cấu trúc repository

```text
.
├── FINAL_NOTEBOOK.ipynb
├── preprocessing.py
├── healthcare-dataset-stroke-data.csv
├── requirements.txt
└── README.md
```

Notebook có sử dụng `preprocessing.py` và tệp CSV dữ liệu. Vì vậy, hãy giữ các tệp này trong cùng thư mục khi chạy dự án.

## 5. Cài đặt và chạy dự án

Notebook của nhóm được thực nghiệm với **Python 3.14.0**. Các thư viện cần thiết được liệt kê trong `requirements.txt`. Hướng dẫn dưới đây áp dụng cho Windows, macOS và Linux; không yêu cầu tạo môi trường ảo.

### Bước 1: Clone repository

Mở Terminal (macOS/Linux) hoặc PowerShell/Terminal (Windows), sau đó chạy:

```bash
git clone <URL_REPOSITORY>
cd <TEN_THU_MUC_REPOSITORY>
```

Thay `<URL_REPOSITORY>` bằng URL repository của nhóm và `<TEN_THU_MUC_REPOSITORY>` bằng tên thư mục sau khi clone.

### Bước 2: Kiểm tra Python

- **Windows:**

  ```powershell
  py --version
  ```

- **macOS/Linux:**

  ```bash
  python3 --version
  ```

Nên sử dụng Python 3.14.0 để phù hợp với môi trường nhóm đã thực nghiệm.

### Bước 3: Cài đặt thư viện

Chạy lệnh tương ứng với hệ điều hành:

- **Windows:**

  ```powershell
  py -m pip install --upgrade pip
  py -m pip install -r requirements.txt
  ```

- **macOS/Linux:**

  ```bash
  python3 -m pip install --upgrade pip
  python3 -m pip install -r requirements.txt
  ```

### Bước 4: Mở và chạy notebook

Mở thư mục dự án bằng VS Code hoặc khởi động Jupyter Notebook/JupyterLab. Mở `FINAL_NOTEBOOK.ipynb`, chọn kernel Python đã cài các thư viện ở bước trên, sau đó chạy các cell theo thứ tự từ trên xuống dưới.

Đảm bảo các tệp `FINAL_NOTEBOOK.ipynb`, `preprocessing.py` và `healthcare-dataset-stroke-data.csv` được giữ trong cùng thư mục dự án như cấu trúc repository. Lưu ý tên tệp và chữ hoa/chữ thường phải chính xác, đặc biệt trên macOS/Linux.

## 6. Các tệp đầu ra

Trong quá trình chạy notebook, một số tệp trung gian và kết quả sẽ được tạo tại thư mục làm việc, ví dụ:

- `train.csv`, `test.csv`: dữ liệu sau khi chia tập.
- `results.csv`, `results_per_fold.csv`: kết quả đánh giá các cấu hình ban đầu.
- `results_tuned_per_fold.csv`, `best_params.json`: kết quả và siêu tham số sau tuning.
- `final_test_results.csv`: kết quả đánh giá trên tập test ở các ngưỡng khác nhau.
- `model_*.joblib`: các mô hình đã huấn luyện và lưu lại.
- `fig_threshold.png`, `fig_cost.png`, `fig_shap_bar.png`, `fig_shap_beeswarm.png`: các biểu đồ phân tích.

Các tệp đầu ra này được tạo khi chạy notebook; không phải tất cả đều cần có sẵn trong repository ban đầu.

## 7. Giới hạn

- Dữ liệu có sự mất cân bằng đáng kể giữa hai lớp, vì vậy chỉ số Accuracy đơn lẻ không phản ánh đầy đủ chất lượng mô hình.
- Kết quả phụ thuộc vào cách chia dữ liệu, phương pháp xử lý mất cân bằng, ngưỡng phân loại và giả định về chi phí bỏ sót/báo động nhầm.
- SHAP hỗ trợ giải thích đóng góp của đặc trưng trong mô hình, nhưng không chứng minh quan hệ nhân quả giữa đặc trưng và đột quỵ.
- Mô hình được xây dựng cho mục đích học tập, không được sử dụng như công cụ chẩn đoán y tế thực tế.
