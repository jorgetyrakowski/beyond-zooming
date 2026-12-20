# E7 實驗計畫：DeepEyes 依偵測到的劣化類型自動呼叫對應的 restorer

狀態：草稿，供組內討論，2026-12-17。

## 1. 目標

替 E6 的 7 種劣化各接一個 restorer。DeepEyes 判斷出某一種劣化時，系統就呼叫對應的 restorer，再讓 DeepEyes 回答原本的題目。要回答的問題是：這樣做能不能比不還原（`none`）答對更多題，而且接近「已知真實類型」的上限（`global oracle`）。

## 2. 已知結果

| 已知結果 | 來源 | 對 E7 的影響 |
|---|---|---|
| 把 restore 工具加進 prompt 讓模型自己呼叫（`prompt_typed`），在 mixed set 比 `none` 低 2.6 分（p = 0.07）。模型很少呼叫，而且幾乎都說是 blur。 | E4、E5c | 讓模型在推理過程中自己呼叫工具，zero-shot 不可行。E7 只把它當對照組。 |
| 工具什麼都不做（placebo），準確率也掉 4.2 分。原因是 system prompt 改變，不是多一輪對話。 | E5c | 推薦的設計不能改動 DeepEyes 的 prompt。 |
| 還原 zoom 的 crop 沒有幫助，還原整張圖才有幫助。例如 OCR 的 motion blur：crop +5.7，整張圖 +18.5。 | E2、O2 | restorer 一律套用在整張圖上。 |
| 「rule 判斷類型，再還原整張圖」在 mixed set 比 `none` 高 4.9 分（p = 0.003），和 oracle 一樣好。 | E5c | 這是現有最好的做法。E7 把判斷者從 rule 換成 DeepEyes 自己。 |
| 逐類型問「這張圖有沒有 X？」的 yes/no 偵測，在 severity 2 和 3 幾乎都通過（誤報率 5% 時 TPR ≥ 80%）。泛用問題「是否劣化」會漏掉雨和雪。 | E6 | 判斷類型用 E6 的逐類型 yes/no 問題，不用泛用問題。 |
| defocus 沒有 restorer 有效，連已知 kernel 的 DPIR 也只有 +1.8（不顯著）。 | O2 | defocus 偵測得到，但預期無法還原。 |
| 過曝用 `expogamma` 只有 +0.7（不顯著），因為截斷的像素救不回來。霧用 `dehaze_dcp` 有 +1.5（p = 0.049），但霧本來就只扣 1.4 分。 | D | 這兩個數字是組員版本的 `overexposure` 和 `haze`，不是 E6 的 `overexposure_ev` 和 `haze_veil`，要重測。 |

## 3. 設計

### 設計 A（推薦）：先偵測，再還原整張圖

1. 偵測：對整張圖問 E6 的 7 題 yes/no（`YN_QUESTIONS`），每題取第一個 token 的 p(yes)。這和 E6 的 F2 probe 完全相同，可以直接重用 `explore/e6_probe.py` 的 `probe_one`。
2. 選類型：每種類型的門檻是 E6 乾淨圖 p(yes) 的第 95 百分位，也就是誤報率 5% 的位置。超過門檻最多的那一種就是判斷結果。沒有任何一種超過門檻，就不還原。
3. 還原：對整張圖套用該類型的 restorer，再把圖縮回原尺寸。
4. 回答：用原本的 DeepEyes prompt 跑完整的 episode，模型照常使用 zoom 工具。

偵測和回答是兩次獨立的請求。DeepEyes 的 prompt 不變，所以沒有 E5c placebo 的 4.2 分損失。

新的 policy 叫 `probe_global`。

門檻只用乾淨圖的分數設定，而且在跑實驗前就固定下來。乾淨圖和 mixed set 用的是同一批 benchmark 圖，報告要寫明這一點。

### 設計 B（對照組）：模型在推理中自己呼叫工具

把 `RESTORE_TOOL_TYPED` 的 `degradation` 選項擴充成 7 種新類型，沿用 `prompt_typed` policy。模型呼叫工具時，系統依它填的類型還原 zoom 的區域。根據 E4 和 E5c，預期這個設計會輸給 `none`。保留它的原因是它最接近「模型自己 call restorer」的原始想法，量一次就能用數字說明為什麼不採用。

## 4. 每種類型的 restorer

選擇條件有三個：

1. 新：優先用 2024 到 2025 年發表、有公開權重的方法。
2. 快：步驟 2 和 3 一共要還原約 12,600 張整張圖。為了在 2 小時內做完，每張圖在 RTX 4090 上平均不能超過 0.5 秒。大部分 repo 沒有寫速度，所以步驟 1 要實測。
3. 有備案：每種類型保留 repo 現有的 restorer。新模型在步驟 1 沒有比較好或太慢，就用備案。

「上限」是 E6 傷害實驗中乾淨圖和退化圖的正確率差，也就是完美 restorer 最多能救回的分數。

| 類型 | 新候選 | 發表與權重 | 備案 | 上限 V* sev 2 / OCR sev 2 |
|---|---|---|---|---|
| `lowlight` | HVI-CIDNet | CVPR 2025，MIT 授權，權重在 Hugging Face（LOLv1、LOLv2、SICE 等） | `lowlight_zerodce` | 5.8 / 0.6 |
| `overexposure_ev` | Exposure-slot | CVPR 2025，權重在 OneDrive 和 Hugging Face（MSEC、SICE、LCDP） | `expogamma` | 9.9 / 3.0 |
| `haze_veil` | DEA-Net | TIP 2024，權重在 Google Drive（RESIDE ITS、OTS、HAZE4K） | `dehaze_dcp` | −0.5 / 0.6 |
| `rain` | Restormer `deraining.pth` | CVPR 2022，官方 release v1.0 有這個檔案（99.9 MB） | 無 | 6.8 / 2.1 |
| `snow` | OneRestore（Snow100K-L 權重） | ECCV 2024，5.98M 參數，權重在 Hugging Face | 不還原 | 2.6 / 0.1 |
| `underwater` | Semi-UIR | CVPR 2023，repo 有 `pretrained/` 資料夾，但 README 沒有說明 | 傳統色彩校正（要新寫） | 6.8 / 0.6 |
| `defocus_blur` | 不換 | | `deblur_defocus`（Restormer） | 28.8 / 27.9 |

各類型的理由：

- 雨：2025 年有新方法公開權重，例如 CVPR 2025 的 CSUD，但我沒查到它們的速度。Restormer 的訓練資料 Rain13K 也是合成雨痕，和我們的 `rain` 最接近。它還能用現有的 `_one2one` 和 spandrel 直接載入，不用新程式。
- 雪：DesnowLite 更小（0.42M 參數，A100 上 1080p 約 57 ms，MIT 授權），但還在投稿 IEEE TIP，沒有通過審查。OneRestore 已經發表，而且同一套程式也有低光、霧、雨的權重，可以當這三種類型的第二個比較對象。
- 水下：2025 年的輕量方法大多沒有公開程式或權重。我沒找到同時符合「新、有權重、輕量」的選項，所以用 2023 年的 Semi-UIR，再加一個傳統方法。
- defocus：2025 年 DPDD 上最好的單張方法（FDIKP，26.42 dB）只比 Restormer（25.98 dB）高 0.44 dB，而且我沒找到它的程式。O2 顯示連已知 kernel 的 DPIR 都沒有增益，所以換新模型預期也沒有差別。

還有兩個限制：

- 環境：HVI-CIDNet 和 OneRestore 的 README 寫 PyTorch 1.13，DEA-Net 寫 1.10。repo 的 `.venv` 是 Python 3.11。步驟 1 要先確認能不能直接載入，必要時另開一個環境只做預先還原。
- 授權：Exposure-slot、OneRestore、DEA-Net 和 Semi-UIR 的 README 沒有寫授權。我們只拿來做研究，不重新散布權重。

上限最大的 defocus 沒有有效的 restorer。所以 E7 的增益主要來自 V* 的雨、水下、過曝和低光。

OCR 上除了 defocus，其他類型的上限都在 3 分以內。所以 OCR 的增益預期很小。

## 5. 假設

在跑實驗前先寫下來，避免事後挑選。

1. H1：在 mixed set 上，`probe_global` 比 `none` 高，而且和 `global oracle` 的差距不顯著，因為 E6 的偵測在 severity 2 和 3 幾乎都通過。
2. H2：設計 B（`prompt_typed`，7 種類型）不比 `none` 好，重現 E4 和 E5c 的結果。
3. H3：增益主要來自 V* 的雨、水下和低光。OCR 的總增益小於 2 分。
4. H4：defocus 和過曝偵測得到，但即使用 oracle 也救不回來。

## 6. 步驟

### 步驟 1：restorer 檢查（不需要 LLM）

1. 下載第 4 節的候選權重，每個包成和 `TOOLS` 一樣的函式（輸入和輸出都是 PIL 影像），加進 `src/restorers.py`。現有的項目都不改。
2. 停掉 vLLM，在 GPU 上對 V* 191 張圖的 7 種類型乘 3 個嚴重度，計算還原前後和乾淨圖的 PSNR 與 SSIM，並記錄每張圖的秒數。退化圖已經存在 `data/e6_degraded`，不用重新產生。
3. 做一張 gallery 目視檢查。
4. 判斷標準：新模型要比備案更接近乾淨圖，而且平均每張不超過 0.5 秒，才採用新模型。否則用備案。

### 步驟 2：已知類型的整張圖還原（`global` + 對應 restorer）

這一步量「類型判斷完全正確」時每個 restorer 的效果，也是設計 A 的上限。

1. 先停掉 vLLM，用 `scripts/precompute_global.py` 在 GPU 上把所有整張圖還原結果算好放進 cache。
2. V*：7 種類型乘 3 個嚴重度，共 21 次。
3. OCR：7 種類型的嚴重度 2，共 7 次，每次 1000 題。
4. 判斷標準：比 `none` 顯著好（McNemar p < 0.05）的 restorer 才算有效。顯著變差的 restorer 從工具箱移除，偵測到該類型時改為不還原。

### 步驟 3：mixed set 比較

1. 在 `src/degrade.py` 新增 `MIXED_TYPES_E7`：乾淨加 7 種新類型，嚴重度 1 到 3，由 sample id 決定。現有的 `MIXED_TYPES` 已經凍結，不能改。
2. V* 用 3 組獨立抽樣（共 573 題），OCR 用 1 組（1000 題）。
3. 每組跑 5 個 policy：`none`、`global oracle`、`probe_global`（設計 A）、`prompt_typed` 7 類（設計 B）、placebo 7 類。

### 步驟 4：分析

1. 每個 policy 和 `none` 比，用 McNemar 檢定。
2. 偵測的混淆表：真實類型對上 `probe_global` 判斷的類型。
3. 乾淨圖被誤判而被還原的比例，以及這些圖的正確率變化。
4. 按真實類型分組的正確率。

## 7. 預估時間

時間根據 E6 傷害實驗的紀錄估算：V* 一次約 6.5 分鐘，OCR 1000 題一次約 55 分鐘。

| 步驟 | 內容 | 時間 |
|---|---|---|
| 1 | 整合新 restorer、PSNR、SSIM 和速度 | 約 4 小時（多半是整合新模型） |
| 2 | 預先還原；V* 21 次；OCR 7 次 | 約 1 小時、2.3 小時、6.5 小時 |
| 3 | V* 5 個 policy 乘 3 組；OCR 5 個 policy | 約 1.6 小時、4.6 小時 |
| 合計 | | GPU 約 16 小時 |

OCR 佔了大部分時間。若改用 E6 探測用的 300 題子集，合計約 8 小時。

## 8. 程式改動

全部重用現有程式，只做增加。

- `src/restorers.py`：新增第 4 節的候選 restorer 和 `underwater_cc`，以及 `rain`、`snow`、`underwater` 的 `FAMILY_TOOL` 項目。
- `src/prompts.py`：新增 `RESTORE_TOOL_TYPED7`（7 種類型的 enum），並擴充 `TYPED_ARG_FAMILY`。
- `src/agent.py`：新增 `probe_global` policy。偵測重用 `probe_one`，還原重用 `global` policy 的 cache 路徑。
- `src/degrade.py`：新增 `MIXED_TYPES_E7`。
- `explore/e7_run.sh`、`explore/e7_analyze.py`：執行腳本和分析。

## 9. 待決定

1. 雪：用 OneRestore（已發表）還是 DesnowLite（更小，但未審查），或是偵測到雪時不還原？雪的上限只有 2.6 分。
2. 過曝：如果 Exposure-slot 在步驟 2 也沒有效果，是否直接在報告寫「截斷的像素無法還原」？
3. OCR 用 1000 題（約 16 小時）還是 300 題（約 8 小時）？
4. 是否同意以設計 A 為主，設計 B 只當對照組？

## 10. 資料來源

查詢日期 2026-12-17。速度和分數都是各論文或 repo 自己報告的數字，還沒有實測。

- HVI-CIDNet：[github.com/Fediory/HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet)
- Exposure-slot：[github.com/kdhRick2222/Exposure-slot](https://github.com/kdhRick2222/Exposure-slot)
- DEA-Net：[github.com/cecret3350/DEA-Net](https://github.com/cecret3350/DEA-Net)
- Restormer 權重：[github.com/swz30/Restormer/releases](https://github.com/swz30/Restormer/releases)
- OneRestore：[github.com/gy65896/OneRestore](https://github.com/gy65896/OneRestore)
- DesnowLite：[github.com/jinliang-ai/DesnowLite](https://github.com/jinliang-ai/DesnowLite)
- Semi-UIR：[github.com/Huang-ShiRui/Semi-UIR](https://github.com/Huang-ShiRui/Semi-UIR)
- CSUD：[github.com/GuangluDong0728/CSUD-Unsupervised-Deraining-CVPR2025](https://github.com/GuangluDong0728/CSUD-Unsupervised-Deraining-CVPR2025)
- FDIKP（defocus）：[arxiv.org/abs/2508.12736](https://arxiv.org/abs/2508.12736)
