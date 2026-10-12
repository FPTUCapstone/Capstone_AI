from app.textutil import normalize_text, restore_diacritics


def test_normalize_text_handles_d_bar():
    assert normalize_text("Đà Nẵng đẹp") == "da nang dep"


def test_normalize_text_is_case_and_space_insensitive():
    assert normalize_text("  Văn   HÓA ") == "van hoa"


def test_restore_diacritics_restores_known_tokens():
    assert restore_diacritics(["van hoa", "AM THUC"], ["Văn hóa", "ẩm thực"]) == ["Văn hóa", "ẩm thực"]


def test_restore_diacritics_keeps_unknown_tokens():
    assert restore_diacritics(["qwe rty"], ["văn hóa"]) == ["qwe rty"]


def test_restore_diacritics_ignores_empty_vocabulary_entries():
    assert restore_diacritics(["qwe rty"], ["", "   "]) == ["qwe rty"]


def test_restore_diacritics_prefers_the_accented_form_over_an_earlier_unaccented_one():
    # Tag/danh mục của POI có thể lưu không dấu. Gặp bản không dấu trước thì vẫn phải lấy bản có dấu.
    assert restore_diacritics(["van hoa"], ["van hoa", "văn hóa"]) == ["văn hóa"]


# ---------- Từ điển dựng sẵn: BE gửi sở thích đã bỏ dấu, request thường không có tag trùng chữ ----------

from app.vocabulary import TRAVEL_TERMS  # noqa: E402


def test_built_in_terms_restore_tokens_the_request_has_no_tag_for():
    assert restore_diacritics(["bien", "am thuc", "van hoa"], []) == ["biển", "ẩm thực", "văn hóa"]


def test_the_web_interest_labels_are_restored_as_a_whole():
    # Nhãn sở thích của web (travelPreferencesTypes.ts) sau khi BE bỏ dấu.
    assert restore_diacritics(["van hoa & di san", "am thuc & cho đem"], []) == ["văn hóa & di sản", "ẩm thực & chợ đêm"]


def test_a_token_made_of_known_terms_is_restored_word_by_word():
    assert restore_diacritics(["tam bien va ngam hoang hon"], []) == ["tắm biển va ngắm hoàng hôn"]


def test_a_tag_of_the_request_wins_over_the_built_in_term():
    assert restore_diacritics(["cho"], ["Chó"]) == ["Chó"]


def test_english_and_unknown_tokens_are_kept():
    assert restore_diacritics(["beach", "museum", "xyz abc"], []) == ["beach", "museum", "xyz abc"]


def test_the_built_in_terms_have_no_two_spellings_for_the_same_unaccented_key():
    seen: dict[str, str] = {}
    for term in TRAVEL_TERMS:
        key = normalize_text(term)
        assert seen.setdefault(key, term) == term, (seen[key], term)


def test_single_syllables_inside_a_longer_token_are_not_guessed():
    # "cho" (chợ/cho), "den" (đền/đèn/đen) có nhiều nghĩa: chỉ khôi phục cụm từ hai chữ trở lên khi ghép từng phần.
    assert restore_diacritics(["do an cho tre em"], []) == ["do an cho tre em"]
