# B3: who decides on a mixed text set (MME-RealWorld OCR, 1000 questions x 3 versions)

Missing cells (fallback used): none

## Decisions (% of images per version)

| decision | clean | lowres2 | motion_blur2 |
|---|---|---|---|
| yn says blurry | 1.2 | 2.1 | 92.3 |
| short side < 400 | 0.1 | 62.5 | 0.1 |
| short side < 600 | 0.5 | 88.8 | 0.5 |
| image rules: lowres | 0.1 | 60.7 | 0.1 |
| image rules: blur | 9.1 | 0.6 | 83.0 |
| image rules: other (noise/jpeg/lowlight -> keep) | 3.8 | 2.4 | 1.4 |

## Size threshold by 2-fold CV (hybrid with bicubic; grid 200..1200 px step 50)

| fold | chosen T | train acc | test acc | test acc at T=400 |
|---|---|---|---|---|
| 0 | 550 | 81.6 | 79.2 | 77.9 |
| 1 | 950 | 79.3 | 81.3 | 80.3 |

## Size threshold curve (hybrid: size rule -> bicubic / SwinIR, else yn -> deblur)

| T (px) | fires: clean | lowres2 | blur2 | pooled acc, bicubic | pooled acc, SwinIR | approx (bicubic) |
|---|---|---|---|---|---|---|
| 300 | 0.1 | 27.0 | 0.1 | 78.2 | 78.3 | 0 |
| 400 | 0.1 | 62.5 | 0.1 | 79.1 | 79.4 | 0 |
| 500 | 0.3 | 70.8 | 0.3 | 79.4 | 79.8 | 0 |
| 600 | 0.5 | 88.8 | 0.5 | 80.3 | 80.9 | 0 |
| 700 | 0.5 | 89.6 | 0.5 | 80.4 | 80.9 | 0 |
| 800 | 0.7 | 91.1 | 0.7 | 80.3 | 80.9 | 0 |
| 1000 | 1.1 | 96.1 | 1.1 | 80.3 | 80.8 | 0 |
| 1200 | 27.0 | 99.8 | 27.0 | 78.7 | 79.2 | 0 |

## Accuracy (composed), size threshold 400 px

| policy | clean | lowres2 | blur2 | pooled [95% CI] | vs never | vs oracle (SwinIR) | GPU-h / 3000 | stage-1 queries | approx |
|---|---|---|---|---|---|---|---|---|---|
| never | 88.7 | 67.8 | 59.5 | 72.0 [70.4, 73.6] | +0/−0, p=1 | +94/−376, p=6e-41 | 0.0 | 0 | 0 |
| always deblur | 87.8 | 76.0 | 78.0 | 80.6 [79.1, 82.0] | +377/−119, p=3e-32 | +51/−75, p=0.04 | 5.8 | 0 | 0 |
| always bicubic | 88.5 | 75.9 | 58.6 | 74.3 [72.7, 75.9] | +180/−110, p=5e-05 | +108/−320, p=2e-25 | 0.2 | 0 | 0 |
| model only (yn -> deblur) | 88.7 | 67.7 | 76.6 | 77.7 [76.2, 79.1] | +220/−50, p=1e-26 | +45/−157, p=1e-15 | 2.7 | 3000 | 0 |
| size rule <400 -> bicubic | 88.7 | 72.0 | 59.5 | 73.4 [71.8, 75.0] | +80/−38, p=0.00014 | +93/−333, p=9e-33 | 0.0 | 0 | 0 |
| size rule <400 -> SwinIR | 88.7 | 72.9 | 59.5 | 73.7 [72.1, 75.2] | +80/−29, p=1e-06 | +65/−296, p=2e-36 | 1.2 | 0 | 2 |
| image rules (E3) -> bicubic / deblur | 88.5 | 71.8 | 74.1 | 78.1 [76.6, 79.6] | +267/−83, p=1e-23 | +52/−150, p=3e-12 | 2.6 | 0 | 0 |
| image rules (E3) -> SwinIR / deblur | 88.5 | 72.6 | 74.1 | 78.4 [76.9, 79.8] | +266/−74, p=1e-26 | +24/−114, p=3e-15 | 3.8 | 0 | 2 |
| hybrid <400: bicubic, else yn -> deblur | 88.7 | 72.0 | 76.6 | 79.1 [77.6, 80.5] | +300/−87, p=2e-28 | +45/−114, p=4e-08 | 2.7 | 2373 | 0 |
| hybrid <400: SwinIR, else yn -> deblur | 88.7 | 72.9 | 76.6 | 79.4 [77.9, 80.8] | +300/−78, p=8e-32 | +17/−77, p=3e-10 | 3.9 | 2373 | 2 |
| oracle (bicubic / deblur) | 88.7 | 75.9 | 78.0 | 80.9 [79.5, 82.3] | +369/−103, p=4e-36 | +39/−55, p=0.12 | 2.9 | 0 | 0 |
| oracle (SwinIR / deblur) | 88.7 | 77.5 | 78.0 | 81.4 [80.1, 82.8] | +376/−94, p=6e-41 | +0/−0, p=1 | 4.8 | 0 | 0 |

Hybrid (SwinIR) vs other policies, pooled McNemar:
- vs always bicubic: +303/−151, p=8e-13
- vs always deblur: +68/−104, p=0.0074
- vs model only (yn -> deblur): +80/−28, p=6e-07
- vs size rule <400 -> SwinIR: +220/−49, p=5e-27
- vs image rules (E3) -> SwinIR / deblur: +48/−18, p=0.00029

Hybrid (SwinIR) tool choice per version (count):
- clean: deblur_motion 12, none 987, sr_swinir 1
- lowres2: deblur_motion 16, none 359, sr_swinir 625
- motion_blur2: deblur_motion 923, none 76, sr_swinir 1
- stage-1 prompt tokens: 5139 per queried image, 4065 per image overall

## Accuracy (composed), size threshold 800 px

| policy | clean | lowres2 | blur2 | pooled [95% CI] | vs never | vs oracle (SwinIR) | GPU-h / 3000 | stage-1 queries | approx |
|---|---|---|---|---|---|---|---|---|---|
| never | 88.7 | 67.8 | 59.5 | 72.0 [70.4, 73.6] | +0/−0, p=1 | +94/−376, p=6e-41 | 0.0 | 0 | 0 |
| always deblur | 87.8 | 76.0 | 78.0 | 80.6 [79.1, 82.0] | +377/−119, p=3e-32 | +51/−75, p=0.04 | 5.8 | 0 | 0 |
| always bicubic | 88.5 | 75.9 | 58.6 | 74.3 [72.7, 75.9] | +180/−110, p=5e-05 | +108/−320, p=2e-25 | 0.2 | 0 | 0 |
| model only (yn -> deblur) | 88.7 | 67.7 | 76.6 | 77.7 [76.2, 79.1] | +220/−50, p=1e-26 | +45/−157, p=1e-15 | 2.7 | 3000 | 0 |
| size rule <800 -> bicubic | 88.7 | 75.9 | 59.4 | 74.7 [73.1, 76.2] | +130/−50, p=2e-09 | +89/−291, p=4e-26 | 0.0 | 0 | 0 |
| size rule <800 -> SwinIR | 88.7 | 77.5 | 59.4 | 75.2 [73.6, 76.7] | +137/−41, p=3e-13 | +54/−240, p=4e-29 | 1.9 | 0 | 14 |
| image rules (E3) -> bicubic / deblur | 88.5 | 71.8 | 74.1 | 78.1 [76.6, 79.6] | +267/−83, p=1e-23 | +52/−150, p=3e-12 | 2.6 | 0 | 0 |
| image rules (E3) -> SwinIR / deblur | 88.5 | 72.6 | 74.1 | 78.4 [76.9, 79.8] | +266/−74, p=1e-26 | +24/−114, p=3e-15 | 3.8 | 0 | 2 |
| hybrid <800: bicubic, else yn -> deblur | 88.7 | 75.8 | 76.5 | 80.3 [78.9, 81.7] | +349/−99, p=1e-33 | +40/−72, p=0.0032 | 2.7 | 2075 | 0 |
| hybrid <800: SwinIR, else yn -> deblur | 88.7 | 77.4 | 76.5 | 80.9 [79.5, 82.3] | +356/−90, p=2e-38 | +5/−21, p=0.0025 | 4.6 | 2075 | 14 |
| oracle (bicubic / deblur) | 88.7 | 75.9 | 78.0 | 80.9 [79.5, 82.3] | +369/−103, p=4e-36 | +39/−55, p=0.12 | 2.9 | 0 | 0 |
| oracle (SwinIR / deblur) | 88.7 | 77.5 | 78.0 | 81.4 [80.1, 82.8] | +376/−94, p=6e-41 | +0/−0, p=1 | 4.8 | 0 | 0 |

Hybrid (SwinIR) vs other policies, pooled McNemar:
- vs always bicubic: +305/−109, p=1e-22
- vs always deblur: +76/−68, p=0.56
- vs model only (yn -> deblur): +137/−41, p=3e-13
- vs size rule <800 -> SwinIR: +219/−49, p=8e-27
- vs image rules (E3) -> SwinIR / deblur: +104/−30, p=9e-11

Hybrid (SwinIR) tool choice per version (count):
- clean: deblur_motion 12, none 981, sr_swinir 7
- lowres2: deblur_motion 9, none 80, sr_swinir 911
- motion_blur2: deblur_motion 922, none 71, sr_swinir 7
- stage-1 prompt tokens: 5778 per queried image, 3997 per image overall

## Live hybrid vs composed

Composed policy for comparison: hybrid <800: bicubic, else yn -> deblur (decisions from the decide / B1 runs); `same tool` = live stage-1 choice equals that composed choice.

| file | n | live acc | composed acc, live decisions | composed acc, composed decisions | live vs composed (live decisions) | same tool | restored |
|---|---|---|---|---|---|---|---|
| clean | 1000 | 88.8 | 88.7 | 88.7 | +11/−10, p=1 | 100.0% | 1.9% |
| lowres2 | 1000 | 75.9 | 75.8 | 75.8 | +19/−18, p=1 | 99.9% | 92.1% |
| motion_blur2 | 1000 | 77.2 | 76.5 | 76.5 | +14/−7, p=0.19 | 100.0% | 92.9% |

Live hybrid pooled: 80.6 [79.3, 82.0]; McNemar (live vs composed policy):
- vs never: +364/−105, p=2e-34
- vs always bicubic: +276/−87, p=5e-24
- vs always deblur: +66/−65, p=1
- vs model only (yn -> deblur): +152/−63, p=1e-09
- vs image rules (E3) -> bicubic / deblur: +133/−58, p=6e-08
- vs oracle (bicubic / deblur): +45/−52, p=0.54
- vs oracle (SwinIR / deblur): +62/−85, p=0.069
