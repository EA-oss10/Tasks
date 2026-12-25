# Legion 5 15IRX10 reklam filmi

`legion5-reklam.mp4`: 44 saniye, 1920×1080, 30 fps, sesli.

Filmdeki laptop: Intel Core i9-14900HX, GeForce RTX 5070, 32 GB DDR5, 1 TB SSD, 15.1" 2.5K OLED 165 Hz.

## Bilmeniz gerekenler

- Laptop, iç parçalar ve ekrandaki lejyoner sahnesi sıfırdan modellendi; hazır model, stok görüntü ya da Lenovo görseli kullanılmadı. Dış ölçüler gerçek ürünün ölçüleridir, ince ayrıntılar (anakart dizilimi, fan kanatları gibi) yorumdur.
- Müzik ve ses efektleri `kaynak/muzik.py` içinde koddan sentezlendi. Telifsizdir, istediğiniz yerde yayınlayabilirsiniz.
- Yazı tipi Archivo (SIL Open Font License, `kaynak/fonts/LICENSE`).
- Legion, Intel Core ve GeForce RTX sahiplerinin markalarıdır. Bu film kişisel bir çalışmadır, resmî Lenovo reklamı değildir.

## Değiştirmek isterseniz

| Ne | Nerede |
|---|---|
| Ekrandaki yazılar ve zamanlamaları | `kaynak/kurgu.py` → `yazilar()` |
| Kamera, ışık, sahneler | `kaynak/shots.py` |
| Laptopun kendisi | `kaynak/model.py`, `kaynak/internals.py` |
| Müzik | `kaynak/muzik.py` |

Filmi yeniden üretmek için: `kaynak/yap.sh` (ekran kartsız 4 çekirdekte yaklaşık 1,5–2 saat).
