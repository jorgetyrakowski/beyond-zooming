# B3 at severity 1: who decides on a mixed text set (MME-RealWorld OCR, 1000 questions x 3 versions: clean + lowres x2 + motion blur 1)

Missing cells (fallback used): none

## Decisions (% of images per version)

| decision | clean | lowres1 | motion_blur1 |
|---|---|---|---|
| yn says blurry | 1.2 | 1.7 | 52.7 |
| short side < 400 | 0.1 | 0.7 | 0.1 |
| short side < 600 | 0.5 | 27.0 | 0.5 |
| short side < 800 | 0.7 | 62.5 | 0.7 |
| image rules: lowres | 0.1 | 0.7 | 0.1 |
| image rules: blur | 9.1 | 2.1 | 59.3 |
| image rules: other (noise/jpeg/lowlight -> keep) | 3.8 | 2.2 | 1.4 |

## Size threshold by 2-fold CV (hybrid with bicubic; grid 200..1200 px step 50)

| fold | chosen T | train acc | test acc | test acc at T=400 |
|---|---|---|---|---|
| 0 | 700 | 86.3 | 83.2 | 82.0 |
| 1 | 1150 | 84.0 | 85.9 | 84.9 |

## Size threshold curve (hybrid: size rule -> bicubic / SwinIR, else yn -> deblur)

| T (px) | fires: clean | lowres1 | blur1 | pooled acc, bicubic | approx (bicubic) |
|---|---|---|---|---|---|
| 300 | 0.1 | 0.5 | 0.1 | 83.4 | 0 |
| 400 | 0.1 | 0.7 | 0.1 | 83.4 | 0 |
| 500 | 0.3 | 1.1 | 0.3 | 83.4 | 0 |
| 600 | 0.5 | 27.0 | 0.5 | 84.0 | 0 |
| 700 | 0.5 | 54.3 | 0.5 | 84.7 | 0 |
| 800 | 0.7 | 62.5 | 0.7 | 84.8 | 0 |
| 1000 | 1.1 | 70.8 | 1.1 | 84.8 | 0 |
| 1200 | 27.0 | 88.8 | 27.0 | 84.9 | 0 |

## Accuracy (composed), size threshold 400 px

| policy | clean | lowres1 | blur1 | pooled [95% CI] | vs never | vs oracle (bicubic) | GPU-h / 3000 | stage-1 queries | approx |
|---|---|---|---|---|---|---|---|---|---|
| never | 88.7 | 80.2 | 70.7 | 79.9 [78.4, 81.3] | +0/−0, p=1 | +69/−274, p=5e-30 | 0.0 | 0 | 0 |
| always deblur | 87.8 | 85.0 | 86.1 | 86.3 [85.0, 87.6] | +280/−87, p=9e-25 | +27/−39, p=0.18 | 6.3 | 0 | 0 |
| always bicubic | 88.5 | 85.3 | 71.1 | 81.6 [80.1, 83.0] | +128/−75, p=0.00024 | +41/−193, p=9e-25 | 0.2 | 0 | 0 |
| model only (yn -> deblur) | 88.7 | 80.4 | 81.2 | 83.4 [82.1, 84.8] | +126/−19, p=1e-20 | +50/−148, p=2e-12 | 1.6 | 3000 | 0 |
| size rule <400 -> bicubic | 88.7 | 80.2 | 70.7 | 79.9 [78.4, 81.3] | +1/−1, p=1 | +68/−273, p=3e-30 | 0.0 | 0 | 0 |
| image rules (E3) -> bicubic / deblur | 88.5 | 80.2 | 80.3 | 83.0 [81.6, 84.4] | +117/−23, p=2e-16 | +50/−161, p=8e-15 | 2.0 | 0 | 0 |
| hybrid <400: bicubic, else yn -> deblur | 88.7 | 80.4 | 81.2 | 83.4 [82.1, 84.8] | +127/−20, p=3e-20 | +49/−147, p=1e-12 | 1.6 | 2991 | 0 |
| oracle (bicubic / deblur) | 88.7 | 85.3 | 86.1 | 86.7 [85.4, 87.9] | +274/−69, p=5e-30 | +0/−0, p=1 | 2.9 | 0 | 0 |

Hybrid (bicubic) vs other policies, pooled McNemar:
- vs always bicubic: +186/−132, p=0.0029
- vs always deblur: +67/−153, p=6e-09
- vs model only (yn -> deblur): +1/−1, p=1
- vs size rule <400 -> bicubic: +126/−19, p=1e-20
- vs image rules (E3) -> bicubic / deblur: +36/−23, p=0.12
- vs never: +127/−20, p=3e-20
- vs oracle (bicubic / deblur): +49/−147, p=1e-12

Hybrid (bicubic) tool choice per version (count):
- clean: bicubic 1, deblur_motion 12, none 987
- lowres1: bicubic 7, deblur_motion 17, none 976
- motion_blur1: bicubic 1, deblur_motion 527, none 472
- stage-1 prompt tokens: 4576 per queried image, 4563 per image overall

## Accuracy (composed), size threshold 800 px

| policy | clean | lowres1 | blur1 | pooled [95% CI] | vs never | vs oracle (bicubic) | GPU-h / 3000 | stage-1 queries | approx |
|---|---|---|---|---|---|---|---|---|---|
| never | 88.7 | 80.2 | 70.7 | 79.9 [78.4, 81.3] | +0/−0, p=1 | +69/−274, p=5e-30 | 0.0 | 0 | 0 |
| always deblur | 87.8 | 85.0 | 86.1 | 86.3 [85.0, 87.6] | +280/−87, p=9e-25 | +27/−39, p=0.18 | 6.3 | 0 | 0 |
| always bicubic | 88.5 | 85.3 | 71.1 | 81.6 [80.1, 83.0] | +128/−75, p=0.00024 | +41/−193, p=9e-25 | 0.2 | 0 | 0 |
| model only (yn -> deblur) | 88.7 | 80.4 | 81.2 | 83.4 [82.1, 84.8] | +126/−19, p=1e-20 | +50/−148, p=2e-12 | 1.6 | 3000 | 0 |
| size rule <800 -> bicubic | 88.7 | 84.2 | 70.8 | 81.2 [79.8, 82.6] | +68/−27, p=3e-05 | +42/−206, p=4e-27 | 0.0 | 0 | 0 |
| image rules (E3) -> bicubic / deblur | 88.5 | 80.2 | 80.3 | 83.0 [81.6, 84.4] | +117/−23, p=2e-16 | +50/−161, p=8e-15 | 2.0 | 0 | 0 |
| hybrid <800: bicubic, else yn -> deblur | 88.7 | 84.3 | 81.3 | 84.8 [83.4, 86.0] | +193/−46, p=1e-22 | +23/−81, p=9e-09 | 1.6 | 2361 | 0 |
| oracle (bicubic / deblur) | 88.7 | 85.3 | 86.1 | 86.7 [85.4, 87.9] | +274/−69, p=5e-30 | +0/−0, p=1 | 2.9 | 0 | 0 |

Hybrid (bicubic) vs other policies, pooled McNemar:
- vs always bicubic: +160/−66, p=3e-10
- vs always deblur: +56/−102, p=0.00031
- vs model only (yn -> deblur): +67/−27, p=4e-05
- vs size rule <800 -> bicubic: +125/−19, p=3e-20
- vs image rules (E3) -> bicubic / deblur: +102/−49, p=2e-05
- vs never: +193/−46, p=1e-22
- vs oracle (bicubic / deblur): +23/−81, p=9e-09

Hybrid (bicubic) tool choice per version (count):
- clean: bicubic 7, deblur_motion 12, none 981
- lowres1: bicubic 625, deblur_motion 15, none 360
- motion_blur1: bicubic 7, deblur_motion 527, none 466
- stage-1 prompt tokens: 5585 per queried image, 4395 per image overall
