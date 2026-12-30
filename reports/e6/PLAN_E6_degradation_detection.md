# E6 實驗計畫：DeepEyes 能否偵測更多種 degradation？

狀態：草稿，供組內討論，2026-12-14。

## 1. 研究問題

DeepEyes-7B 能否只看影像，就判斷出下列七種 degradation：low light、overexposure、defocus blur、snow、rain、haze、underwater（色偏）？如果可以，模型就能把影像送到對應的 restorer。如果不行，就必須改由 rule 或訓練來做這個決定。

## 2. 已知結果

以下來自組員的 repo（`beyond-zooming`，E5a、E3、E4、E5c）與 Experiment B 報告。

| 已知結果 | 來源 | 對 E6 的影響 |
|---|---|---|
| V* 整張圖、severity 2 的 6 選 1 命名：blur 99.5–100%、low light 90.1%、noise 12.6%、JPEG 0%、low resolution 0% | E5a | low light 與 blur 是已知的正例，E6 重測它們作為對照錨點。 |
| OCR 上問「是否模糊」的 yes/no：92.3% 的模糊圖回答 yes，乾淨圖只有 1.2% | B1 | 二元問題在 severity 2 的 blur 上有效。 |
| 同一問題在輕度模糊（severity 1）只抓到 52.7% | B3 sev. 1 | 偵測率取決於 severity，E6 必須測 3 個 severity。 |
| Low resolution：4 種 prompt 中 3 種等於亂猜，最好的那種其實反映題目難度 | B2 | prompt 形式會改變結果，E6 至少要測兩種形式。 |
| x8 時模型偵測得到 low resolution，但此時修復幾乎沒幫助 | B2 follow-up 2 | 只看偵測不夠，E6 也要量每種 degradation 造成的準確率損失。 |
| 不用模型的 size rule 與最好的 prompt 一樣好 | B2、E3 | E6 每種新類型都需要一個 no-reference rule baseline。 |
| 在小 crop 上，模型把 31% 的乾淨 crop 說成 blur | E5a | E6 只對整張圖做 probe。 |
| 模型回答的是「看不看得清楚」，不是「有沒有劣化」 | B2 follow-up 1 | E6 必須量乾淨圖上的誤報，並比較命名題與 yes/no 題。 |

目前的解釋（報告第 10 節）：Qwen2.5-VL 以原始尺寸、28x28 的 patch 編碼影像。若劣化在每個 patch 內都看得到（blur、變暗），模型就偵測得到。若每個 patch 仍是乾淨的（bicubic 縮小），模型就偵測不到。

## 3. 假設

在跑實驗前先寫下假設，避免分析時事後挑選。

1. H1，全域光度變化：low light、overexposure、haze、underwater 色偏會改變每個 patch。模型在 severity 2 與 3 能偵測到（在誤報率 ≤ 5% 時，TPR ≥ 80%）。
2. H2，defocus blur：與 E5a 的 Gaussian blur 一樣，模型在 severity 2 與 3 能偵測到，但在 severity 1 會漏掉很多。
3. H3，疊加型（rain、snow）：模型能說出名稱，但泛用的「影像品質是否劣化」問題會漏掉它們。模型把天氣當成場景內容，而不是品質缺陷。
4. H4，可偵測與有傷害不一定重疊：至少有一種類型可偵測但幾乎不影響準確率，或相反。
5. H5，RL 訓練：DeepEyes 與原始 Qwen2.5-VL-7B-Instruct 偵測得到的類型相同，RL 沒有改變感知能力。

## 4. 要新增的 degradation

所有新函式加到 `src/degrade.py`，介面與現有函式相同。每個函式都是確定性的，用 sample id 透過 `_rng(key)` 設定亂數種子。空間尺寸依短邊相對 1024 px 縮放（`_scale`），與現有的 blur 類型相同。下表參數是初步猜測，步驟 1 會用 gallery 目視調整。

| 類型 | 劣化模型 | severity 1 / 2 / 3（初步） | repo 中已有的 restorer |
|---|---|---|---|
| `lowlight` | 現有：gamma 與 gain | (1.5, 0.45) / (2.0, 0.30) / (2.5, 0.18) | `lowlight_zerodce`、`lowlight_gamma` |
| `overexposure` | 在 linear light 乘上 EV 增益，再截斷在 1.0 | +1 / +2 / +3 EV | 無（只有 `autocontrast` 可當弱選項） |
| `defocus_blur` | disk（pillbox）kernel，常見的失焦模型 | 半徑 3 / 6 / 12 px | `deblur_defocus`（Restormer）、帶 kernel 的 `deblur_dpir` |
| `haze` | 大氣散射模型 I = J t + A (1 - t)，t 全圖一致 | t = 0.7 / 0.5 / 0.3，A 約 0.9 | 無 |
| `rain` | 有種子的雨痕層，沿單一角度模糊後疊加，再加輕微霧化 | 密度 x1 / x2 / x4 | 無（上游 Restormer 有 deraining 權重） |
| `snow` | 有種子、大小不一、邊緣柔和的雪花，再加輕微霧化 | 密度 x1 / x2 / x4 | 無 |
| `underwater` | 各通道衰減 I_c = J_c t_c + B_c (1 - t_c)，t_c = exp(-b_c d)，紅色衰減最多 | d = 1 / 2 / 4 | 無 |

備註：

- 保留現有的 `gauss_blur` 作為參考 blur，可在相同半徑下比較 disk kernel 與 Gaussian kernel。
- v1 的 haze 使用全圖一致的 transmission。用單眼深度模型估計深度會更真實，列為後續選項，因為大多數 OCR 影像是近距離招牌，深度範圍很小。
- `imagecorruptions` 套件（ImageNet-C）已有 `snow`、`fog`、`brightness`、`defocus_blur`，可以重用。但它的尺寸參數是針對 224 px 影像，若使用就必須用 `_scale` 重新縮放空間參數。

## 5. 資料

分兩條線。Track A 有題目與答案，因此也能量傷害。Track B 使用真實劣化照片，檢驗合成結果能否遷移。

Track A，在現有 benchmark 上做合成劣化：

- V*：191 題，物體類，有 ground-truth box。
- MME-RealWorld OCR：從現有 1000 題中分層抽 300 題（`load_mmerw_ocr`）跑 probe grid。傷害實驗用完整 1000 題。
- 條件：clean 加上 7 類型 x 3 severity，每張圖共 22 個版本。舊類型（`motion_blur`、`gauss_blur`、`lowres`、`noise`、`jpeg`）在 severity 2 也跑一次，作為與 E5a 對照的錨點。

Track B，真實劣化（只測偵測，沒有題目）。盡量使用成對資料，讓乾淨的那一半內容相同：

| 類型 | 候選資料集 | 是否有成對乾淨影像 |
|---|---|---|
| low light | LOL | 有 |
| overexposure | SICE（多曝光序列） | 有 |
| defocus blur | DPDD | 有 |
| haze | O-HAZE、RESIDE SOTS outdoor | 有 |
| rain | SPA-Data（真實雨） | 有（pseudo ground truth） |
| snow | Snow100K realistic set | 無 |
| underwater | UIEB | 有 reference，但 reference 仍是水下場景 |

每類約 100 張，偵測率的 95% CI 約為正負 8 個百分點。下載前要先確認每個資料集的授權允許研究使用。

## 6. Probe 形式

每次 probe 都是對整張圖額外問一次，影像尺寸與 DeepEyes 看到的相同（`to_model_size`）。不用 system prompt，greedy decoding，最多 64 tokens，直接重用 `agent.probe()`。DeepEyes 作答用的 prompt 完全不改（E4：任何修改都會掉 1–4 分）。

- F1，命名題（E5a 形式）：一題選擇題，選項為 clean、low resolution、blur、noise、JPEG、low light、overexposure、haze/fog、rain、snow、underwater 色偏，共 11 個，每個 sample 打亂順序。產出 confusion matrix。
- F2，逐類型 yes/no 加 logprobs：每種類型問一題，例如「Is this image affected by haze or fog (a gray, low-contrast veil)? Answer yes or no.」從第一個 token 的 `top_logprobs` 讀出 p(yes)（vLLM 的 OpenAI server 會回傳）。每個（影像, 類型）得到一個分數，因此能畫完整 ROC 曲線而不只是一個點，也能消除模型偏向回答 clean 的傾向。F2 另外問一題泛用問題：「Is the visual quality of this image degraded?」
- F3，自由描述（選做、小規模）：「Describe any image quality problems in this image.」每個條件跑 50 張，用關鍵字表把文字對應到類型。F3 用來檢驗 F1 的選項列表是否造成偏差。

成本：F2 對同一張圖問 8 題。影像放在訊息最前面，vLLM 的 prefix caching 可以重用影像 token。步驟 2 先在 20 張圖上量實際成本，再跑完整 grid。

## 7. 模型與 baseline

- DeepEyes-7B（`ChenShawn/DeepEyes-7B`）：主要模型。
- Qwen2.5-VL-7B-Instruct：RL 之前的同一個 backbone（H5）。使用同一份 probe 程式，只換 `--model`。
- No-reference rules：在 `rules.features()` 中為每種類型加一個特徵：平均亮度（low light）、過曝截斷像素比例（overexposure）、dark channel 平均（haze）、Lab 色偏（underwater）、Laplacian variance（blur）、有方向性的高頻能量（rain）。閾值擬合方式同 E3（30% 校準、70% 測試）。如果模型贏不過這些免費的 rule，額外的 query 就沒有價值。
- 選做的外部偵測器：DA-CLIP（all-in-one restoration）的 degradation 分類器。它涵蓋我們多數類型，但不含 underwater。使用前要先確認它實際的 label 集合。

## 8. 指標與判定規則

對每個（類型, severity）與每個模型：

- F1：正確命名比例、乾淨圖上的誤報率、confusion matrix。
- F2：p(yes) 的 AUROC（同一批影像，劣化版對乾淨版）、乾淨圖 FPR 5% 時的 TPR，以及 cross-talk matrix（在劣化 Y 的影像上，問題 X 的平均 p(yes)）。
- 用 `scoring.bootstrap_ci` 算 95% CI，成對比較（例如 DeepEyes 對 Qwen）用 exact McNemar（`scoring.mcnemar`）。

判定規則（現在就固定）：F2 必須在 FPR ≤ 5% 時達到 TPR ≥ 80%。若某類型在某 severity 於兩個 benchmark 都達標，就算在該 severity「可偵測」。B1 的 blur 通過此規則（92.3% / 1.2%），B2 的 low resolution 不通過。

## 9. 步驟

Priority 1 是最小可交付結果。報告預定 2026-12-18 凍結實驗，priority 1 必須在那之前完成，否則組內要同意延後凍結。

| 步驟 | 優先度 | 內容 | 規模 |
|---|---|---|---|
| 1 | 1 | 實作 6 個新函式並加 unit test（尺寸不變、確定性、severity 單調）。在 3 張 OCR 與 3 張 V* 影像上做每種類型 x severity 的 gallery，組員目視調參。 | 只用 CPU |
| 2 | 1 | 擴充 `agent.probe()`，加入 `--probe_format mc11 / yn` 與 logprob 輸出。在 20 張圖上量 token 與時間。 | 20 張 x 22 條件 |
| 3 | 1 | 在 Track A 上用 DeepEyes 跑 F1 與 F2，22 個條件加 5 個錨點。 | 491 張 x 27 條件，每張 1 + 8 次 query |
| 4 | 1 | 傷害：每種新類型在 severity 2 跑 DeepEyes `--policy none`，V*（191）與 OCR（1000）。 | 7 類型 x 2 benchmark，完整 episode |
| 5 | 2 | 用 Qwen2.5-VL-7B-Instruct 重跑步驟 3（H5）。 | 同步驟 3 |
| 6 | 2 | Rule baseline：特徵、擬合、held-out 準確率。 | 只用 CPU |
| 7 | 2 | Track B：在真實資料集上跑 F1 與 F2。 | 約 700 對 |
| 8 | 3 | 在 V* 上跑 severity 1 與 3 的傷害實驗。 | 7 類型 x 2 severity |
| 9 | 3 | 對通過判定且有 restorer 的類型，做兩階段實驗（F2 決定，再接 B1 pipeline）。 | 同 B1 |

## 10. 主圖

每個（類型, severity）畫一個點。x 軸是相對乾淨圖的準確率損失（步驟 4 與 8），y 軸是可偵測度（F2 在 FPR 5% 時的 TPR）。四個象限直接回答本專案的問題：

- 有傷害且可偵測：可以讓模型自己決定。
- 有傷害但不可偵測：要靠 rule 或訓練，如 low resolution。
- 可偵測但無傷害：不需要偵測。
- 兩者皆否：忽略。

## 11. 風險與干擾因素

- 內容線索：模型可能因為雨傘或濕街道而說 rain，而不是因為雨痕。Track A 與大部分 Track B 使用同場景的乾淨/劣化成對影像來控制。UIEB 的 underwater 無法這樣控制，所以它在 Track B 的結果是場景辨識，不是品質偵測。
- 合成的真實性：天氣疊加可能看起來很假，模型偵測到的可能是合成痕跡而不是天氣。Track B 用來檢驗這點。
- 不同類型的 severity 無法直接比較：像素半徑與霧的濃度單位不同。主圖的傷害軸把它們放到同一個尺度上。
- F1 的選項偏差：11 個選項偏長，用小規模的 F3 檢驗。
- vLLM 不是 bit-exact：相同設定重跑約有 2% 答案翻轉，2 分以內的差異需要做檢定。
- B 系列的決策程式（yn prompt、`hybrid_global`）還不在公開 repo。步驟 2 只能從 `agent.probe()` 開始，除非報告作者先把程式推上去。

## 12. 待組內決定的問題

1. 2026-12-18 凍結是否仍是期限？若是，只能完成 priority 1。
2. 新的 11 選 1 列表要包含舊類型（noise、JPEG、low resolution），還是 E6 只測 7 種新類型加 clean？
3. Track B 哪些資料集能下載（授權與硬碟空間）？
4. haze、rain、snow、underwater 在 repo 中沒有 restorer，步驟 9 的 restorer 由誰負責？
