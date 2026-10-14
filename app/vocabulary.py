"""Từ du lịch tiếng Việt có dấu, để khôi phục dấu cho sở thích mà BE gửi sang đã bỏ dấu.

BE bỏ dấu sở thích (TravelerPreferenceScoring.NormalizePreferenceToken: "biển" thành "bien"). Service khôi phục dấu
trước hết từ tag/danh mục của chính request; từ điển này là phương án dự phòng khi request không có tag trùng chữ,
vì model embedding hiểu chữ không dấu kém và xếp hạng gần như ngẫu nhiên (đo trên GPU ngày 2026-10-12).

Nguồn (2026-10-12):
- nhãn sở thích của web: Capstone_FE src/features/account/preferences/travelPreferencesTypes.ts (INTEREST_OPTIONS);
- danh mục mẫu của web và mobile, và các màn hình cũ của web (Nhiếp ảnh, Lịch sử, Mua sắm…);
- danh mục và tag tiếng Việt trong training/llm/poi_catalog*.json (OpenStreetMap);
- một số từ du lịch thường gặp.

Mỗi dạng không dấu chỉ ứng với một từ (test kiểm tra); từ nhiều nghĩa như "cho" (chợ/chó) lấy nghĩa du lịch. Không có
"trà" đứng một mình: "tra" dễ khớp nhầm tên riêng như "Sơn Trà".
Tiếng Anh ("beach", "museum") không cần khôi phục.
"""

from __future__ import annotations

# Nhãn sở thích của web, giữ nguyên cả cụm để khôi phục đúng nhãn người dùng chọn.
WEB_INTEREST_LABELS = (
    "văn hóa & di sản",
    "thiên nhiên & sinh thái",
    "ẩm thực & chợ đêm",
    "phiêu lưu & khám phá",
    "nghỉ dưỡng & biển",
    "mua sắm & giải trí",
    "bảo tàng & triển lãm",
    "cuộc sống về đêm",
)

TRAVEL_TERMS: tuple[str, ...] = (
    *WEB_INTEREST_LABELS,
    # Danh mục mẫu và màn hình cũ của web/mobile.
    "di sản & danh thắng", "danh lam & di sản", "danh lam", "danh lam thắng cảnh", "nhiếp ảnh", "chụp ảnh",
    "phiêu lưu", "khám phá", "nghỉ dưỡng", "sinh thái", "giải trí", "triển lãm", "chợ đêm",
    # Danh mục và tag tiếng Việt trong danh mục POI (OpenStreetMap).
    "biển", "biểu tượng", "bánh mì", "bánh ngọt", "bãi biển", "bình dân", "bình minh", "bún bò", "bảo tàng", "chùa",
    "chăm pa", "chợ", "cung đình", "cà phê", "cà phê muối", "công giáo", "công trình", "công viên",
    "công viên giải trí", "công viên nước", "cơm gà", "cổ vật", "cổng thành", "cửa hàng lưu niệm",
    "cửa hàng thủ công", "danh thắng", "di sản", "di tích", "dạo bộ", "gia đình", "gốm", "hang động", "hải sản",
    "khu bảo tồn thiên nhiên", "khu ẩm thực", "kiến trúc", "kiến trúc cung đình", "làng nghề", "lăng mộ", "lăng tẩm",
    "lịch sử", "may đo", "mua sắm", "món gà", "món hàn", "món nhật", "món pháp", "món quốc tế", "món thái",
    "món việt", "món á", "món ý", "món ấn", "nghệ thuật", "ngắm biển", "ngắm cảnh", "ngồi ngoài trời", "nhà cổ",
    "nhà hàng", "nhà thờ", "nông nghiệp", "núi", "phòng tranh", "phượt", "phật giáo", "phế tích", "phố cổ",
    "quán bar", "quán cà phê", "quán pub", "quán ăn", "rừng", "suối khoáng nóng", "sông hương", "sông nước",
    "thiên nhiên", "thuyền thúng", "thư giãn", "thủ công", "tiệm kem", "tiệm may", "trung tâm thương mại",
    "trà sữa", "tráng miệng", "trò chơi", "trải nghiệm", "tác phẩm nghệ thuật", "tâm linh", "tượng phật",
    "tắm biển", "voọc chà vá", "vòng quay", "văn hóa", "vườn", "về đêm", "xưởng thủ công", "yên tĩnh", "ăn vặt",
    "điêu khắc đá", "điểm ngắm cảnh", "điểm tham quan", "đài tưởng niệm", "đèn lồng", "đèo", "đặc sản",
    "đặc sản địa phương", "đền", "đồ nướng", "ẩm thực",
    # Từ du lịch thường gặp khác.
    "ẩm thực đường phố", "món chay", "đồ chay", "ăn chay", "hoàng hôn", "ngắm hoàng hôn", "lễ hội", "âm nhạc",
    "đảo", "lặn biển", "thác", "thác nước", "suối", "hồ", "sông", "cầu", "leo núi", "đi bộ", "đạp xe",
    "sống ảo", "cảnh đẹp", "đồi", "hang", "làng", "đền thờ", "miếu",
    "kiến trúc pháp", "phố đi bộ", "cà phê sách", "trải nghiệm địa phương", "văn hóa chăm", "di sản thế giới",
)
