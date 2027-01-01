"""Write labels/draft/ie_gold.json from the source content of the resumes.

    python scripts/draft_labels.py

The drafts never use output of the system. They become labels only after a person
has compared them with the real files: see scripts/review_page.py.
cv20 and cv23 were typed from the Canva designs.
"""
import json
import sys
from pathlib import Path

from resume_data import RESUMES

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from make_dataset import MAIN  # noqa: E402
from src.extract import CONTENT_FIELDS, empty_content, mark_current  # noqa: E402

CV20 = dict(
    name="Nguyễn Minh Khang", email="khang.nguyen@example.com", phone="0900 000 020", location="TP. Hồ Chí Minh",
    links=["example.com/minhkhang"],
    summary="Tìm vị trí thực tập AI từ 6 tháng để đưa mô hình thị giác máy tính và NLP vào sản phẩm thực tế, đồng thời học cách triển khai và giám sát mô hình.",
    education=[dict(institution="Đại học Công nghệ Phương Nam", degree="Cử nhân", field_of_study="Trí tuệ nhân tạo",
                    gpa="8.4/10", start_date="2023-09", end_date="2027-06")],
    experience=[dict(company="Công ty TNHH Dữ liệu Sao Mai", title="Thực tập sinh AI", location="Thành phố Hồ Chí Minh",
                     start_date="2026-06", end_date="2026-08",
                     description=["Gán nhãn, làm sạch hơn 5.000 ảnh sản phẩm.",
                                  "Huấn luyện lại mô hình TensorFlow, tăng độ chính xác từ 86% lên 91%.",
                                  "Đóng gói API dự đoán bằng FastAPI và Docker."])],
    skills=["Python", "C++", "SQL", "TensorFlow", "Keras", "scikit-learn", "NumPy", "pandas", "OpenCV", "Hugging Face",
            "FastAPI", "Docker", "Git"],
    projects=[
        dict(name="Nhận diện bệnh trên lá lúa", url=None, technologies=["TensorFlow", "Keras", "OpenCV"],
             start_date="2025-09", end_date="2026-01",
             description=["Xây dựng mô hình phân loại 4 loại bệnh lá lúa bằng transfer learning với EfficientNet.",
                          "Tôi phụ trách tiền xử lý, tăng cường dữ liệu và huấn luyện trên khoảng 3.200 ảnh.",
                          "Mô hình đạt F1 0.89 trên tập kiểm thử và chạy được trên web demo."]),
        dict(name="Chatbot hỏi đáp quy chế học vụ", url=None, technologies=["Python", "Hugging Face", "FastAPI"],
             start_date="2026-02", end_date="2026-05",
             description=["Phát triển chatbot truy xuất thông tin từ sổ tay sinh viên bằng mô hình embedding tiếng Việt.",
                          "Tôi thiết kế pipeline chia đoạn, lập chỉ mục và đánh giá trên 120 câu hỏi mẫu.",
                          "Hệ thống trả đúng đoạn tài liệu cho 84% câu hỏi."])],
    certifications=[dict(name="TensorFlow for Deep Learning", issuer=None, date="2025-03"),
                    dict(name="Machine Learning cơ bản", issuer=None, date="2024-08")],
    awards=[dict(title="Giải Ba cuộc thi AI sinh viên cấp trường", issuer=None, date="2025-12"),
            dict(title="Học bổng khuyến khích học tập", issuer=None, date="2025")],
    languages=["Tiếng Anh (TOEIC 820)"],
)
CV23 = dict(
    name="Phạm Gia Huy", email="huy.pham.ds@example.com", phone="0900 000 023", location="Cần Thơ",
    links=["example.com/giahuy"],
    summary="Mình thích tìm câu chuyện đằng sau số liệu và kể lại bằng biểu đồ dễ hiểu. Mong được thực tập vị trí Data Analyst để học cách làm việc với dữ liệu thật.",
    education=[dict(institution="Đại học Đồng Bằng Số", degree="Cử nhân", field_of_study="Khoa học dữ liệu",
                    gpa="3.4/4.0", start_date="2024-09", end_date="2028-06")],
    skills=["Python", "SQL", "pandas", "NumPy", "Tableau", "Thống kê", "Excel"],
    projects=[
        dict(name="Dự báo nhu cầu thuê xe đạp công cộng", url=None, technologies=["Python", "pandas", "scikit-learn"],
             start_date="2026-03", end_date="2026-06",
             description=["Sử dụng dữ liệu thuê xe theo giờ kết hợp thông tin thời tiết để dự báo nhu cầu.",
                          "Mình xây dựng đặc trưng theo thời gian và thử mô hình Random Forest của scikit-learn.",
                          "Sai số MAPE giảm từ 31% của mô hình cơ sở xuống còn 18%."]),
        dict(name="Bảng điều khiển doanh thu quán cà phê", url=None, technologies=["SQL", "Tableau"],
             start_date="2025-09", end_date="2025-12",
             description=["Thiết kế cơ sở dữ liệu nhỏ cho đơn hàng của một quán cà phê giả lập với hơn 10.000 giao dịch.",
                          "Mình viết truy vấn SQL tổng hợp doanh thu theo giờ, món và ngày trong tuần.",
                          "Bảng điều khiển Tableau giúp nhận ra khung giờ thấp điểm để đề xuất khuyến mãi."])],
    activities=[dict(organization="CLB Dữ liệu", role="Thành viên", start_date="2024-10", end_date="present", description=None)],
    languages=["Tiếng Việt", "Tiếng Anh (TOEIC 785)"],
)
SOURCES = {**RESUMES, "cv20": CV20, "cv23": CV23}


def to_label(source, as_of):
    label = empty_content()
    second_page = MAIN[MAIN.index(source["break_before"]):] if source.get("break_before") else []
    for field in CONTENT_FIELDS:
        value = source.get(field)
        if not value:
            continue
        if isinstance(value[0], dict):
            items = []
            for item in value:
                item = dict(item)
                if "start_date" in item:
                    item["is_current"] = item["end_date"] == "present"
                    item["end_date"] = None if item["is_current"] else item["end_date"]
                item["page"] = 2 if field in second_page else 1
                items.append(item)
            value = items
        label[field] = value
    return mark_current(label, as_of)


def main():
    dataset = json.loads((ROOT / "labels" / "dataset.json").read_text(encoding="utf-8"))
    labels = {r["resume_id"]: to_label(SOURCES[r["resume_id"]], dataset["as_of"]) for r in dataset["resumes"] if r["split"]}
    target = ROOT / "labels" / "draft" / "ie_gold.json"
    if target.exists():
        sys.exit(f"{target} exists. Delete it first if your corrections in it are no longer needed.")
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(labels)} draft labels in {target}")


if __name__ == "__main__":
    main()
