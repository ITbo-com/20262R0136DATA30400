import json

from src.data import clean_text, load_catalog, load_taxonomy, load_test, load_train


def test_clean_text_replaces_br_with_space():
    assert clean_text("Great.<br /><br />Works well") == "Great. Works well"


def test_clean_text_strips_other_tags():
    assert clean_text("<b>Bold</b> text") == "Bold text"


def test_clean_text_unescapes_entities():
    assert clean_text("Tom &amp; Jerry &quot;cup&quot;") == 'Tom & Jerry "cup"'


def test_clean_text_keeps_escaped_angle_brackets():
    # 태그 제거가 엔티티 복원보다 먼저여야 원래 글자가 지워지지 않는다
    assert clean_text("x &lt; y &gt; z") == "x < y > z"


def test_clean_text_removes_video_marker():
    assert clean_text("Nice [[VIDEOID:abc123def]] mug") == "Nice mug"


def test_clean_text_collapses_whitespace():
    assert clean_text("  a \n\t b  ") == "a b"


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def test_loaders_read_utf8_json(tmp_path):
    _write_json(tmp_path / "catalog.json", [
        {"item_id": "I00000", "title": "Café mug", "store": "", "features": "", "description": ""}])
    _write_json(tmp_path / "train_gold.json", [
        {"query_id": "TR00000", "item_id": "I00000", "category_path": "A > B > C > D", "reviews": []}])
    _write_json(tmp_path / "test_queries.json", [{"query_id": "TE00000", "reviews": []}])
    assert load_catalog(tmp_path)[0]["title"] == "Café mug"
    assert load_train(tmp_path)[0]["item_id"] == "I00000"
    assert load_test(tmp_path)[0]["query_id"] == "TE00000"


def test_load_taxonomy_skips_blank_lines(tmp_path):
    (tmp_path / "category_taxonomy.txt").write_text(
        "Bath > A > B > C\n\nHome Décor Products > X > Y > Z\n", encoding="utf-8")
    assert load_taxonomy(tmp_path) == ["Bath > A > B > C", "Home Décor Products > X > Y > Z"]
