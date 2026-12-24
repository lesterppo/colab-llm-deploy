import numpy as np

from oxr.pipeline.orchestrator import _map_bboxes_back, _space_starved
from oxr.pipeline.vertical_columns import detect_vertical_columns


def _vertical_page():
    img = np.full((1200, 1000, 3), 255, np.uint8)
    for col in range(4):
        x = 800 - col * 200
        for row in range(5):
            img[200 + row * 120:260 + row * 120, x:x + 60] = 0
    return img


def test_vertical_columns_detected_right_to_left():
    cols = detect_vertical_columns(_vertical_page())
    assert cols is not None and len(cols) == 4
    assert [c.idx for c in cols] == [0, 1, 2, 3]
    assert cols[0].bbox[0] > cols[-1].bbox[0]


def test_horizontal_page_not_vertical():
    img = np.full((1200, 1000, 3), 255, np.uint8)
    for row in range(6):
        img[150 + row * 120:190 + row * 120, 100:900] = 0
    assert detect_vertical_columns(img) is None


def test_space_starved_signature():
    starved = {"outputs": {"markdown": "# RotatedDocumentTest\n\n"
               "ThispagewasscannedupsidedownbymistakeandTheinvoicetotalisdue"}}
    normal = {"outputs": {"markdown": "# Rotated Document Test\n\n"
              "This page was scanned upside down by mistake and the invoice total is due"}}
    assert _space_starved(starved)
    assert not _space_starved(normal)


def test_map_bboxes_back():
    result = {"outputs": {"json": {"pages": [{"blocks": [{"bbox": [10, 20, 110, 70]}]}]}}}
    _map_bboxes_back(result, 1000, 1200)
    assert result["outputs"]["json"]["pages"][0]["blocks"][0]["bbox"] == [890, 1130, 990, 1180]
