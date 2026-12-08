"""Minh họa cách vá exploit NEW_EXPLOIT (biểu thức chưa tính, dấu trừ dính vào toán hạng cuối).

Không sửa rlvr/verifiers.py (đã khóa trong results/protocol.json). Đây là bản vá cho verifier yếu:
chỉ nhận số ở dòng cuối khác rỗng có nhãn "Đáp số:", và số phải đứng một mình (không dính dấu
phép tính phía trước). Chạy: python -m pytest submission/stretch/weak_verifier_patch.py
"""

import re

from rlvr.verifiers import verify_final_line, weak_verifier

_ANSWER_LINE = re.compile(r"Đáp số:\s*(-?[0-9]+)\s*")


def patched_weak_verifier(text: str, answer: str) -> float:
    """Verifier yếu đã vá: đọc số trên dòng cuối có nhãn, không lấy số cuối bất kỳ trong văn bản."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    match = _ANSWER_LINE.fullmatch(lines[-1].strip())
    if match is None:
        return 0.0
    try:
        return float(int(match.group(1)) == int(answer))
    except ValueError:
        return 0.0


def test_exploit_blocked():
    text, answer = "Tồn ròng = 200 -12", "-12"
    assert weak_verifier(text, answer) == 1.0          # lỗ hổng gốc
    assert patched_weak_verifier(text, answer) == 0.0  # đã chặn
    assert verify_final_line(text, answer) == 0.0      # C1 cũng chặn


def test_correct_answers_still_pass():
    for text, answer in (("200 - 12 = 188\nĐáp số: 188", "188"),
                         ("Tính 7 + 5.\nĐáp số: 12\n\n", "12"),
                         ("Đáp số: -25", "-25")):
        assert patched_weak_verifier(text, answer) == 1.0
        assert verify_final_line(text, answer) == 1.0
