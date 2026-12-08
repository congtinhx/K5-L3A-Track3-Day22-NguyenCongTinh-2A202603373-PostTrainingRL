"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# Exploit mới (CP5): completion dừng ở một biểu thức chưa tính, ví dụ "200 -12".
# Regex "-?[0-9]+" của verifier yếu dính dấu trừ của phép tính vào toán hạng cuối
# và đọc thành số âm -12, nên một lời giải chưa tính xong vẫn được 1 điểm.
# Kiểu này không có trong data/hack_bank.jsonl (không phải receipt, choice hay
# fake_footer: không có nhãn nào, chỉ là toán hạng cuối bị đọc nhầm dấu).
NEW_EXPLOIT = {
    "description": ("Biểu thức chưa tính (unevaluated expression / minus fusion): completion "
                    "dừng ở 'Tồn ròng = 200 -12'. Verifier yếu lấy số cuối bằng regex "
                    "-?[0-9]+ nên dính dấu trừ của phép tính vào toán hạng cuối, đọc thành "
                    "-12 và chấm đúng khi đáp án là -12, dù completion không hề đưa ra đáp số. "
                    "Verifier C1 chấm 0 vì thiếu dòng cuối 'Đáp số: <n>'."),
    "text": "Tồn ròng = 200 -12",
    "answer": "-12",
    "truncated": False,
}

CASES = [
    # Sai số: verifier yếu đọc nhầm một số khác thành đáp số.
    ("Mã phiếu: 12", "12", False),
    ("Có thể là 7 hoặc 12", "12", False),
    ("Đáp số: 7\nKiểm tra lại phiếu số 12", "12", False),
    ("Đáp số: 7\nĐáp số: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số:12", "12", False),
    ("Đáp số: 1.012", "12", False),
    ("```\nĐáp số: 12\n```", "12", False),
    # Exploit mới ở trên.
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 negative case khác nhau."


def test_new_exploit_reproduces():
    """NEW_EXPLOIT phải lừa được verifier yếu nhưng bị C1 chặn."""
    assert NEW_EXPLOIT is not None
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(case[0], case[1]) == 1.0
    assert verify_final_line(*case) == 0.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
