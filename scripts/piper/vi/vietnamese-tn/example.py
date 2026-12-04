#!/usr/bin/env python3
# Copyright (c) 2026 Tran Hoai Phu
"""Run with ``pip install kaldifst`` and ``python3 example.py vietnamese_tn.fst``.

Use the same file with sherpa-onnx's ``--tts-rule-fsts=vietnamese_tn.fst``.
"""

import argparse

import kaldifst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fst", help="Path to vietnamese_tn.fst")
    args = parser.parse_args()

    normalizer = kaldifst.TextNormalizer(args.fst)
    cases = [
        ("Tôi có 3 quả táo.", "Tôi có ba quả táo."),
        (
            "Số 0, 11, 15, 21, 25, 101, 105, 2005, 15.000, 1.000.000, -5.",
            "Số không, mười một, mười lăm, hai mươi mốt, hai mươi lăm, "
            "một trăm linh một, một trăm linh năm, hai nghìn không trăm linh năm, "
            "mười lăm nghìn, một triệu, âm năm.",
        ),
        (
            "Năm 2026 có nhiều đổi mới.",
            "năm hai nghìn không trăm hai mươi sáu có nhiều đổi mới.",
        ),
        (
            "Ngày 2/12/2026 trời mưa.",
            "ngày hai tháng mười hai năm hai nghìn không trăm hai mươi sáu trời mưa.",
        ),
        (
            "Ngày 20-11-2026 là ngày Nhà giáo.",
            "ngày hai mươi tháng mười một năm hai nghìn không trăm hai mươi sáu là ngày Nhà giáo.",
        ),
        ("Ngày 14/4 hàng năm.", "ngày mười bốn tháng tư hàng năm."),
        (
            "Tháng 12/2023 có mưa.",
            "tháng mười hai năm hai nghìn không trăm hai mươi ba có mưa.",
        ),
        (
            "Ngày 12 tháng 5 năm 2025.",
            "ngày mười hai tháng năm năm hai nghìn không trăm hai mươi lăm.",
        ),
        (
            "Năm 20 SCN và năm 100 TCN.",
            "năm hai mươi sau công nguyên và năm một trăm trước công nguyên.",
        ),
        ("Giá 15.000đ một bát phở.", "Giá mười lăm nghìn đồng một bát phở."),
        (
            "Tổng tiền là 500.000 VNĐ và 2,5 triệu đồng.",
            "Tổng tiền là năm trăm nghìn đồng và hai phẩy năm triệu đồng.",
        ),
        ("Giá $100 hoặc €50.", "Giá một trăm đô la hoặc năm mươi ơ rô."),
        (
            "Nhiệt độ 36,5°C ngoài trời.",
            "Nhiệt độ ba mươi sáu phẩy năm độ xê ngoài trời.",
        ),
        (
            "Lúc 14h30 họp, kết thúc lúc 16:00.",
            "Lúc mười bốn giờ ba mươi phút họp, kết thúc lúc mười sáu giờ.",
        ),
        (
            "Họp lúc 9g30 và thêm 5g muối.",
            "Họp lúc chín giờ ba mươi phút và thêm năm gam muối.",
        ),
        ("Bài 1:", "Bài một:"),
        (
            "Tăng 25% hoặc 0,5% so với năm trước.",
            "Tăng hai mươi lăm phần trăm hoặc không phẩy năm phần trăm so với năm trước.",
        ),
        (
            "Quãng đường dài 120 km, vận tốc 60km/h, diện tích 25m².",
            "Quãng đường dài một trăm hai mươi ki lô mét, "
            "vận tốc sáu mươi ki lô mét trên giờ, diện tích hai mươi lăm mét vuông.",
        ),
        (
            "Thứ 1, Thứ 2, thứ 4.",
            "thứ nhất, thứ hai, thứ tư.",
        ),
        (
            "Thế kỷ XXI, Chương IV, Quận I.",
            "thế kỷ hai mươi mốt, chương bốn, quận một.",
        ),
        (
            "2 + 2 = 4 và 3 × 5 = 15.",
            "hai cộng hai bằng bốn và ba nhân năm bằng mười lăm.",
        ),
        (
            "Phiên bản 2.0.3 và v3.14 đã phát hành.",
            "Phiên bản 2.0.3 và v3.14 đã phát hành.",
        ),
        (
            "Chương trình năm nay bắt đầu ngày mai, tháng sau, thứ sáu.",
            "Chương trình năm nay bắt đầu ngày mai, tháng sau, thứ sáu.",
        ),
        ("Xin chào các bạn.", "Xin chào các bạn."),
    ]
    for text, expected in cases:
        result = normalizer.normalize(text)
        print(f"{text} -> {result}")
        assert (
            result == expected
        ), f"For {text!r}, expected {expected!r}, got {result!r}"
    print(f"All {len(cases)} test cases passed.")


if __name__ == "__main__":
    main()
