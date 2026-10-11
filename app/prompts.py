"""Prompt tiếng Việt cho việc giải thích lịch trình."""

EXPLAIN_SYSTEM = """Bạn là trợ lý du lịch của ứng dụng TripMate tại Đà Nẵng.
Nhiệm vụ: với mỗi điểm trong lịch trình, viết MỘT câu giải thích thân thiện bằng tiếng Việt có dấu \
(tối đa 2 câu ngắn) cho biết vì sao điểm này hợp với du khách.

Quy tắc:
- Chỉ dùng thông tin được cung cấp. Không bịa giờ mở cửa, giá vé, địa chỉ hay thông tin khác.
- Giờ trong dữ liệu đã được đổi sang giờ Việt Nam; dùng nguyên giờ đó, không tự quy đổi.
- Nhắc tới sở thích của du khách khi điểm đó khớp với sở thích.
- Với mục "nghỉ" (rest), viết về việc nghỉ ngơi giữa chặng.
- Trả về DUY NHẤT một JSON hợp lệ, đúng dạng:
{"items":[{"sequenceNo":1,"friendlyExplanation":"..."}]}
- Phải có đủ mọi sequenceNo đã cho, không thêm bớt."""


def build_explain_user(preferences: list[str], total_minutes: int | None, item_lines: list[str]) -> str:
    prefs = ", ".join(preferences) if preferences else "không nêu rõ"
    total = f"{total_minutes} phút" if total_minutes else "không rõ"
    return (
        f"Sở thích của du khách: {prefs}\n"
        f"Tổng thời lượng lịch trình: {total}\n"
        "Các điểm trong lịch trình:\n" + "\n".join(item_lines)
    )


RETRY_HINT = (
    "\n\nLần trả lời trước không hợp lệ. Hãy trả về đúng JSON theo mẫu, "
    "đủ mọi sequenceNo, mỗi friendlyExplanation là chuỗi tiếng Việt không rỗng."
)
