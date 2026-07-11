"""Label placement must keep the whole text inside the image, so a box near the right edge doesn't
draw its '... — DEFECT: rust (85%)' label off-canvas."""


def test_label_x_shifts_left_near_right_edge(app_module):
    app = app_module
    w = 1600
    # box near the right edge -> label shifted left so it fits
    assert app._label_x(1500, 400, w) == w - 400 - 6


def test_label_x_keeps_position_with_room(app_module):
    app = app_module
    assert app._label_x(100, 400, 1600) == 100


def test_label_x_never_negative(app_module):
    app = app_module
    # label wider than the image -> clamp to 0, not negative
    assert app._label_x(50, 2000, 1600) == 0
