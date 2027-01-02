#!/usr/bin/env python3
# Copyright    2026  Doruk Dumlu
"""Check the Turkish rule FSTs with kaldifst, in the order sherpa-onnx applies them.

  pip install kaldifst
  python3 example.py turkish-tn/tr_tn_1_ordinals.fst,turkish-tn/tr_tn_2_codes.fst,...

Pass the same comma-separated list to sherpa-onnx's --tts-rule-fsts.
"""

import argparse

import kaldifst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fsts", help="Comma-separated rule FSTs, in order")
    args = parser.parse_args()

    normalizers = [kaldifst.TextNormalizer(f) for f in args.fsts.split(",")]
    cases = [
        (
            "Borcunuz 1.250,50 TL.",
            "Borcunuz bin iki yüz elli lira elli kuruş.",
        ),
        (
            "100 TL'ye kadar.",
            "yüz lira'ya kadar.",
        ),
        (
            "Hesabınıza ₺250 iade yapıldı.",
            "Hesabınıza iki yüz elli lira iade yapıldı.",
        ),
        (
            "Ücret $15.",
            "Ücret on beş dolar.",
        ),
        (
            "Faiz %3,5 oldu.",
            "Faiz yüzde üç virgül beş oldu.",
        ),
        (
            "Prim 15% arttı.",
            "Prim yüzde on beş arttı.",
        ),
        (
            "Değer 0,05.",
            "Değer sıfır virgül sıfır beş.",
        ),
        (
            "Nüfus 15.000.000 kişi.",
            "Nüfus on beş milyon kişi.",
        ),
        (
            "Sıcaklık -5 derece.",
            "Sıcaklık eksi beş derece.",
        ),
        (
            "Saat 3'te gelin.",
            "Saat üç'te gelin.",
        ),
        (
            "Son ödeme 05.03.2026'da.",
            "Son ödeme beş mart iki bin yirmi altı'da.",
        ),
        (
            "Başvuru 2026-11-14 tarihinde.",
            "Başvuru on dört kasım iki bin yirmi altı tarihinde.",
        ),
        (
            "Saat 14.30'da arayacağız.",
            "Saat on dört otuz'da arayacağız.",
        ),
        (
            "Hafta içi 09:00-18:00 açığız.",
            "Hafta içi dokuz'dan on sekiz'e açığız.",
        ),
        (
            "Kodunuz 0718.",
            "Kodunuz sıfır yedi bir sekiz.",
        ),
        (
            "Bizi 0850 222 23 35 numarasından arayın.",
            "Bizi sıfır sekiz yüz elli, iki yüz yirmi iki, yirmi üç, otuz beş "
            "numarasından arayın.",
        ),
        (
            "IBAN TR12 0006 4000 0011 2345 6789 01.",
            "i be a ne te re bir iki, sıfır sıfır sıfır altı, dört sıfır sıfır "
            "sıfır, sıfır sıfır bir bir, iki üç dört beş, altı yedi sekiz dokuz, "
            "sıfır bir.",
        ),
        (
            "Lütfen 3. taksiti ödeyin.",
            "Lütfen üçüncü taksiti ödeyin.",
        ),
        (
            "II. Dünya Savaşı sonrası.",
            "ikinci Dünya Savaşı sonrası.",
        ),
        (
            "5-6 kişi geldi.",
            "beş altı kişi geldi.",
        ),
        (
            "Fiyata KDV dahil.",
            "Fiyata ka de ve dahil.",
        ),
        (
            "IŞIK SOKAK",
            "ıŞıK SOKAK",
        ),
        (
            "Sürüm 2.0.3 çıktı.",
            "Sürüm iki nokta sıfır nokta üç çıktı.",
        ),
        (
            "Toplam 3. Sonra bitiyor.",
            "Toplam üç. Sonra bitiyor.",
        ),
        (
            "Merhaba, nasılsınız?",
            "Merhaba, nasılsınız?",
        ),
        (
            "Oran -5% oldu.",
            "Oran eksi yüzde beş oldu.",
        ),
        (
            "Mesafe 0.5 km.",
            "Mesafe sıfır virgül beş kilometre.",
        ),
        (
            "Tutar 35,0 TL.",
            "Tutar otuz beş virgül sıfır lira.",
        ),
        (
            "Saat 09.00 ile 17.00 açığız.",
            "Saat dokuz ile on yedi açığız.",
        ),
        (
            "Geçen yıl 5 10 20 kişi geldi.",
            "Geçen yıl beş, on, yirmi kişi geldi.",
        ),
        (
            "Takip 7340 1129 58.",
            "Takip yedi üç dört sıfır, bir bir iki dokuz, beş sekiz.",
        ),
        (
            "Getiri 5%-10% arası.",
            "Getiri yüzde beş ile yüzde on arası.",
        ),
        (
            "Ağırlık 2,00 kg.",
            "Ağırlık iki kilogram.",
        ),
        (
            "Sürüm 0.9 çıktı.",
            "Sürüm sıfır nokta dokuz çıktı.",
        ),
        (
            "Faiz %5,00'e çıktı.",
            "Faiz yüzde beş'e çıktı.",
        ),
        (
            "Oran %35,00'dan düştü.",
            "Oran yüzde otuz beş virgül sıfır sıfır'dan düştü.",
        ),
        (
            "%30,00'luk indirim var.",
            "yüzde otuz'luk indirim var.",
        ),
        (
            "%30,00'lık indirim var.",
            "yüzde otuz virgül sıfır sıfır'lık indirim var.",
        ),
        (
            "Kur 40,00'tan açıldı.",
            "Kur kırk'tan açıldı.",
        ),
        (
            "Kur 40,00'dan açıldı.",
            "Kur kırk virgül sıfır sıfır'dan açıldı.",
        ),
        (
            "100 TL’ye kadar.",
            "yüz lira'ya kadar.",
        ),
        (
            "KDV’yi ödeyin.",
            "ka de ve'yi ödeyin.",
        ),
        (
            "Sıcaklık -5'e düştü.",
            "Sıcaklık eksi beş'e düştü.",
        ),
        (
            "Enflasyon -%5 oldu.",
            "Enflasyon eksi yüzde beş oldu.",
        ),
        (
            "%5-%10 arası faiz.",
            "yüzde beş ile yüzde on arası faiz.",
        ),
        (
            "09:00-18:00 saatleri arasında açığız.",
            "dokuz ile on sekiz saatleri arasında açığız.",
        ),
        (
            "₺12,50 ödedim, 100 USD'ye aldım.",
            "on iki lira elli kuruş ödedim, yüz dolar'a aldım.",
        ),
        (
            "$2,5 milyar yatırım.",
            "iki virgül beş milyar dolar yatırım.",
        ),
        (
            "12500000 TL kredi.",
            "on iki milyon beş yüz bin lira kredi.",
        ),
        (
            "Tutar:1.250,50 TL",
            "Tutar: bin iki yüz elli lira elli kuruş",
        ),
        (
            "Doğum tarihi 1985-03-12.",
            "Doğum tarihi on iki mart bin dokuz yüz seksen beş.",
        ),
        (
            "3. Sk. No:5",
            "üçüncü sokak numara beş",
        ),
        (
            "100 200 300 kişi",
            "yüz, iki yüz, üç yüz kişi",
        ),
    ]
    for text, expected in cases:
        result = text
        for normalizer in normalizers:
            result = normalizer.normalize(result)
        print(f"{text} -> {result}")
        assert (
            result == expected
        ), f"For {text!r}, expected {expected!r}, got {result!r}"
    print(f"All {len(cases)} test cases passed.")


if __name__ == "__main__":
    main()
