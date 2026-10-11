from app.textutil import build_accent_map, normalize, restore_accents, strip_accents


def test_strip_accents_handles_d_bar():
    assert strip_accents("Đà Nẵng đẹp") == "Da Nang dep"


def test_normalize_is_case_and_space_insensitive():
    assert normalize("  Văn   HÓA ") == "van hoa"


def test_restore_known_token():
    m = build_accent_map(["văn hóa", "ẩm thực"])
    assert restore_accents("van hoa", m) == "văn hóa"
    assert restore_accents("AM THUC", m) == "ẩm thực"


def test_unknown_token_unchanged():
    assert restore_accents("lặn biển", build_accent_map(["văn hóa"])) == "lặn biển"


def test_map_ignores_unaccented_and_empty_inputs():
    assert build_accent_map(["museum", "", None]) == {}
