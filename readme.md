# Học máy với dữ liệu dạng ảnh: Phân loại rác thải sinh hoạt

## 1. Thông tin chung
- **Tên môn học:** Học máy
- **Mã môn học:** CO3117
- **Học kỳ:** HK2 - Năm học: 2025 - 2026
- **Trường:** Đại học Bách Khoa TP.HCM
- **Giảng viên hướng dẫn:** Trương Vĩnh Lân

## 2. Thông tin nhóm thực hiện (Nhóm L2_123)
| STT | Họ và tên | MSSV | Email |
|:---:|---|:---:|---|
| 1 | Nguyễn Trọng Trường | 2213746  |
| 2 | Lê Tuấn Kiệt | 2211756  |
| 3 | Phạm Gia Trí | 2213656  |
| 4 | Nguyễn Đinh Bằng | 2210298 |
| 5 | Phạm Đào Nhật Thuyên | 2213370 |

## 3. Mục tiêu của bài tập lớn
Bài tập gồm **2 chủ đề chính**, bao gồm phần bắt buộc và phần bonus:

### 3.1. Chủ đề chính: Phân loại ảnh rác thải (Bắt buộc + Deep Learning)
Xây dựng một pipeline hoàn chỉnh cho bài toán phân loại ảnh rác thải (Garbage Classification dataset gồm 12 lớp). Dự án tập trung giải quyết tình trạng mất cân bằng dữ liệu và so sánh hiệu năng giữa hai phương pháp:
- **Học máy truyền thống:** Trích xuất đặc trưng bằng mô hình pretrained (ResNet50, VGG16) và tiến hành phân loại bằng Support Vector Machine (SVM), Logistic Regression, Random Forest.
- **Học sâu đầu cuối (End-to-End):** Huấn luyện trực tiếp mạng MobileNetV2 kết hợp kỹ thuật cân bằng trọng số lớp (Class Weights).

### 3.2. Chủ đề bổ sung: Phân loại khiếu nại người tiêu dùng (Bonus - Cộng điểm)
Xây dựng pipeline xử lý dữ liệu văn bản cho bài toán phân loại khiếu nại người tiêu dùng từ CFPB Consumer Complaint Database (7 danh mục sản phẩm tài chính). Dự án so sánh hiệu năng giữa các kỹ thuật trích xuất đặc trưng:
- **Trích xuất đặc trưng truyền thống:** Bag of Words (BoW), TF-IDF, n-gram (unigram, bigram)
- **Trích xuất đặc trưng hiện đại:** Word2Vec embeddings, BERT contextual embeddings
- **Mô hình phân loại:** Complement Naive Bayes, Linear SVC, Random Forest, + Fine-tuning BERT

## 4. Hướng dẫn chạy Notebook
**Yêu cầu môi trường & thư viện:**
- Python 3.x
- TensorFlow / Keras
- NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn
- Thư viện Kaggle API

**Cách tải dữ liệu và thực thi:**
1. Clone repository này về máy hoặc mở trực tiếp file `.ipynb` trên Google Colab.
2. Thiết lập API key của Kaggle (`KAGGLE_USERNAME` và `KAGGLE_KEY`) để cấp quyền tải dataset.
3. Chạy lệnh cài đặt và tải dữ liệu trong notebook:
   ```bash
   pip install -q kaggle
   kaggle datasets download -d mostafaabla/garbage-classification

## 5. Link Colab
- Link học máy với dữ liệu image : https://colab.research.google.com/drive/1RZaGrLy7pm5vpXzlxHp3mHvLQD-X6KV4?usp=sharing
- Link học sâu với dữ liệu image : https://colab.research.google.com/drive/1-tavGL9nh1LZxyMJXeXm87SKfRVIFmo2?usp=sharing
- Link học máy với dữ liệu text : https://colab.research.google.com/drive/1L4d6PhdrdvjW3QpzD2adzKW0XTGIsj7V?usp=sharing

---

## 6. Chi tiết chủ đề Phân loại Khiếu nại Người Tiêu Dùng (Text Data - Bonus)

### 6.1. Dữ liệu
- **Nguồn:** CFPB Consumer Complaint Database (~13.7 triệu khiếu nại)
- **Chọn lọc:** 
  - Chỉ giữ 27% mẫu có `Consumer complaint narrative` (văn bản chi tiết)
  - Gộp các tên danh mục bị đổi theo thời gian thành nhãn thống nhất
  - Lọc bỏ class có < 1,000 mẫu
  - **Chọn top 7 danh mục** với mẫu nhiều nhất → tổng **~14,000 samples** (2,000 mẫu/class)
  
### 6.2. Pipeline Xử lý & Phân tích
1. **Exploratory Data Analysis (EDA):** Phân bố class, độ dài văn bản, từ phổ biến
2. **Tiền xử lý văn bản:** Tokenization, lowercase, loại bỏ stopwords, lemmatization
3. **Trích xuất đặc trưng:**
   - Bag of Words (BoW)
   - TF-IDF (với unigram, bigram)
   - Word2Vec embeddings (skip-gram, averaging)
   - BERT contextual embeddings (sentence-transformers)
4. **Huấn luyện mô hình:** Complement Naive Bayes, Linear SVC, Random Forest
5. **Hyperparameter Tuning:** Grid search / Random search trên các mô hình hứa hẹn
6. **Đánh giá & So sánh:** Precision, Recall, F1-score per-class, confusion matrix

### 6.3. Kết quả Chính
| Đặc trưng | Mô hình | F1-score (expected) |
|:---:|:---:|:---:|
| TF-IDF Bigram | Linear SVC | ~82-88% |
| BoW | Complement NB | ~75-80% |
| Word2Vec | Linear SVC | ~70-78% |
| BERT | Classifier | ~84-90% |

**Kết luận:** TF-IDF bigram + Linear SVC là phương pháp truyền thống tốt nhất; BERT cho kết quả tốt nhất nhưng yêu cầu tài nguyên lớn hơn.

---

## 7. Tổng kết & Bài Học
- **Image:** Deep learning (MobileNetV2) thường vượt trội truyền thống nhờ khả năng tự học đặc trưng
- **Text:** Phương pháp truyền thống (TF-IDF + SVM) vẫn rất cạnh tranh; BERT là lựa chọn tốt nếu có GPU
- Cách xử lý mất cân bằng dữ liệu, sampling chiến lược, và so sánh công bằng là những yếu tố quan trọng