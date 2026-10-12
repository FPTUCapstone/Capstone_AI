from app.textutil import normalize_text, restore_diacritics


def test_normalize_text_handles_d_bar():
    assert normalize_text("Đà Nẵng đẹp") == "da nang dep"


def test_normalize_text_is_case_and_space_insensitive():
    assert normalize_text("  Văn   HÓA ") == "van hoa"


def test_restore_diacritics_restores_known_tokens():
    assert restore_diacritics(["van hoa", "AM THUC"], ["Văn hóa", "ẩm thực"]) == ["Văn hóa", "ẩm thực"]


def test_restore_diacritics_keeps_unknown_tokens():
    assert restore_diacritics(["lan bien"], ["văn hóa"]) == ["lan bien"]


def test_restore_diacritics_ignores_empty_vocabulary_entries():
    assert restore_diacritics(["van hoa"], ["", "   "]) == ["van hoa"]


def test_restore_diacritics_prefers_the_accented_form_over_an_earlier_unaccented_one():
    # Tag/danh mục của POI có thể lưu không dấu. Gặp bản không dấu trước thì vẫn phải lấy bản có dấu.
    assert restore_diacritics(["van hoa"], ["van hoa", "văn hóa"]) == ["văn hóa"]
