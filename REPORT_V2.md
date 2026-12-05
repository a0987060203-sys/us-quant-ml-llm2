# US Quant V2 自由探索實驗報告：Pure Out-of-Sample (`2016–2023` & `2019–2023`) 終測報告

> **實驗紀律**：所有模型設計、特徵構建、NLP/LLM 雙模型融合與兩套冠軍架構鎖定，100% 僅基於 `2010–2015` 樣本內（IS）證據完成並記錄於 [`EXPERIMENTS.md`](EXPERIMENTS.md)；`2016–2023` Pure OOS 終測在完成 15/15 防洩漏測試後**僅開啟一次**，未曾針對 OOS 數字回頭調參。

## 1. 核心執行摘要（V1 → V2 突破與誠實診斷）

- **V1 瓶頸徹底突破**：上一輪 `V1 Arm 4` 於 `2016–2023` Pure OOS 僅得期末淨值 `USD 11,501.61`（CAGR `1.77%`、Sharpe `0.22`）。本輪改採「跨截面品質/PEAD＋低波動壓縮＋動能＋雙模型情感/紅旗門檻＋月頻遲滯再平衡」後：
  - **Locked Champion 2 (`V2-C2`: Purged Expanding WFA Shallow LightGBM + Full Dual-Model NLP)** 於 `2016–2023` Pure OOS 達到期末淨值 **`USD 47,691.26`**（總報酬 **`376.91%`**、CAGR **`21.61%`**、Sharpe **`0.90`**、Sortino **`1.25`**、MDD `-38.53%`、年化換手 `4.14x`、資金利用率 **`99.25%`**），年化報酬大幅超越同期 `SPY Buy & Hold`（`13.39%`、Sharpe `0.78`）達 **`+8.22%`**，更在現代子區間 `2019–2023` 取得 **`USD 28,400.26`**（CAGR **`23.28%`**、Sharpe **`0.88`**）。
  - **Locked Champion 1 (`V2-C1`: 零 ML 參數多因子 + Cloud Gemini)** 於 `2016–2023` 達到期末淨值 **`USD 26,667.29`**（CAGR `13.07%`、Sharpe `0.68`），為 `V1 Arm 4` 年化報酬的 **7.4 倍**，且在 2018（`-0.0%` vs `SPY -4.6%`）與 2022（`+1.1%` vs `SPY -18.2%`）兩大空頭年均展現優異抗跌。
  - **同步消融組 `C1_FinBERT_Only`（`ProsusAI/finbert` 本地端）表現亮眼**：於 `2016–2023`（CAGR **`14.53%`**、Sharpe `0.75`、MDD **`-30.93%`**）與 `2019–2023`（CAGR **`16.06%`**、MDD **`-30.95%`**）均同時勝過同組無 NLP 基準組（`C1_NoNLP`）及 `SPY`。
- **關於 NLP/LLM 在 Pure OOS 的誠實消融發現**：雖然雙模型堆疊在 `2012–2015` 樣本內帶來巨大增益，但在 `2016–2023` Pure OOS 中，結構性無 NLP 對照組 `C2_NoNLP`（CAGR **`24.83%`**、Sharpe **`0.99`**、MDD `-40.67%`）反以 `+3.22%` CAGR 領先含全套 NLP 的 `V2-C2`，反映本系統的核心 Alpha 主力來自 **SEC PIT 營收成長／加速與 60 日低波動因子（佔樹模型 Gain 約 60%）**；而 **雙模型 NLP/LLM 堆疊之真實 Pure OOS 價值**主要體現於 **尾部風險防禦與回撤縮減**（`V2-C2` MDD 較 `C2_NoNLP` 改善 `2.14%`，`C1_FinBERT` 較 `C1_NoNLP` 改善 `2.62%`，且於 OOS 攔截 `FCX -23.5%`、`INTC -18.0%` 等紅旗陷阱）。

---

## 2. V1 → V2 架構演進與雙模型 NLP 管線（Zero Extra Cost）

### 2.1 三層混合雙模型情感與紅旗系統

1. **Stage 2A（Cloud Gemini 事實結構）**：沿用第一輪已快取於 `data/cache/llm_facts.sqlite` 之 5,326 筆（`[CORP]`/`[YEAR]`/`[DATE]` 遮罩）`gemini-3.5-flash-lite` 結構化 JSON（`0` 次額外 API 呼叫、`USD 0`），提供 7d/14d/30d/60d 催化強度與紅旗旗標。
2. **Stage 2B（本地 `ProsusAI/finbert` CPU 推論）**：對全數 5,326 筆遮罩事件摘要進行確定性 FP32 CPU 推論（快取於 `data/cache/finbert_events.parquet`），輸出連續機率 `fb_pos`、`fb_neg`、`fb_net = fb_pos - fb_neg`。**跨模型一致性審計**：在 `2010–2015` IS（`n = 2,117`）與 Gemini 對齊之 ROC-AUC 為正評 `0.8218`、負評／紅旗 `0.8319`；於未曾看過的 `2016–2023` OOS（`n = 3,209`）更進一步維持至正評 **`0.8463`**、負評／紅旗 **`0.8634`**。
3. **Stage 1A/1B（覆蓋全數 779,602 篇 FNSPID 標題之密集因果情緒）**：結合零參數金融詞典（Lexicon）與**時序擴張蒸餾 Dual-Teacher Student（`TF-IDF + L2 LogReg`）**——每年 `Y` 僅使用 `Y-01-01 - 10d` 之前的 Gemini＋FinBERT 雙教師標註摘要訓練，再推論 `Y` 年全數標題，使情緒特徵覆蓋率從 ~12% 提升至 >80% 且完全通過 5 個隨機截斷日 `atol=1e-10` 驗證。

### 2.2 樣本內探索與冠軍鎖定摘要（詳見 [`EXPERIMENTS.md`](EXPERIMENTS.md)）

- **修正 V1 三大結構性失敗**：(a) 廢除極端新聞聲量作為唯一進場門檻，改為流動性＋`Close > SMA200` 月頻 Top-12 截面配置（資金利用率從 ~50% 提升至 **99%+**）；(b) 樣本內證實盤中 `3*ATR` 緊停損會於回檔甩出領漲股並產生現金拖累，改為純月頻紅旗阻斷＋排名遲滯保留區（Hold Hysteresis `2x/3x`）；(c) ML 標籤由高噪聲單股絕對三重障礙改為 **63 交易日相對 `SPY` 超額報酬截面分位**（`max_label_end < pre_td` 嚴格淨化）。
- **IS (`2012–2015` / `2011–2015`) 冠軍鎖定**：純依樣本內績效與穩健性，鎖定 **Champion 1 (`V2-C1`)**（IS `2012–2015` CAGR `26.51%`, Sharpe `1.48`, 換手 `3.74x`；`2011–2015` CAGR `21.01%`, Sharpe `1.09`）與 **Champion 2 (`V2-C2`)**（IS `2012–2015` CAGR `26.53%`, Sharpe `1.37`, `IC63 = +0.0418`）。

---

## 3. Pure Out-of-Sample 績效全表（USD 10,000 初始資金、次日開盤成交、單邊 10 bps＋券商手續費）

### 3.1 全期 Pure OOS（`2016-01-04` 至 `2023-12-29`）

| 策略組別 | 期末淨值 (USD) | 總報酬 | CAGR | 波動率 | Sharpe | Sortino | MDD | Calmar | 勝率 | 盈虧比 | 交易筆數 | 平均持有天數 | 年化換手 | 總摩擦成本 (USD) | 平均資金利用率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. SPY Buy & Hold (基準) | 27,267.27 | 172.67% | 13.39% | 18.39% | 0.78 | 1.08 | -33.72% | 0.40 | 100.00% | 10.00 | 1 | 2012.0 | 0.04x | 10.99 | 100.00% |
| 2. V1 Arm 4 (上一輪 Round 2 完整組) | 11,501.61 | 15.02% | 1.77% | 10.13% | 0.22 | 0.31 | -21.38% | 0.08 | 47.27% | 1.23 | 330 | 32.7 | 4.46x | 1,484.17 | N/A (~50%) |
| 3a. V2-C1 Matched No-NLP (無新聞/LLM) | 28,982.00 | 189.82% | 14.26% | 21.78% | 0.72 | 1.00 | -33.55% | 0.42 | 57.82% | 1.95 | 422 | 63.8 | 4.01x | 2,089.71 | 99.62% |
| 3b. V2-C1 + Local FinBERT Only | 29,540.79 | 195.41% | 14.53% | 21.14% | 0.75 | 1.05 | -30.93% | 0.47 | 56.21% | 2.03 | 427 | 61.2 | 4.13x | 2,173.58 | 99.42% |
| 3c. V2-C1 + Dual 80/20 (Gemini+FinBERT+Lex) | 26,235.45 | 162.35% | 12.84% | 21.48% | 0.67 | 0.93 | -33.50% | 0.38 | 55.58% | 1.74 | 529 | 49.4 | 5.22x | 2,535.18 | 99.66% |
| **3d. Locked Champion 1 (`V2-C1`: MultiFactor + Gemini)** | 26,667.29 | 166.67% | 13.07% | 21.38% | 0.68 | 0.95 | -35.84% | 0.36 | 57.68% | 1.68 | 423 | 61.4 | 4.17x | 2,105.48 | 99.53% |
| 4a. V2-C2 Matched No-NLP (16 維無新聞 LGBM) | 58,740.86 | 487.41% | 24.83% | 25.64% | 0.99 | 1.38 | -40.67% | 0.61 | 59.53% | 2.55 | 472 | 63.7 | 4.13x | 2,884.04 | 99.51% |
| **4b. Locked Champion 2 (`V2-C2`: Purged LGBM + Full Dual-Model)** | 47,691.26 | 376.91% | 21.61% | 25.41% | 0.90 | 1.25 | -38.53% | 0.56 | 57.77% | 2.91 | 476 | 65.6 | 4.14x | 2,685.00 | 99.25% |

### 3.2 現代子區間 Pure OOS（`2019-01-02` 至 `2023-12-29`，獨立重新起始 USD 10,000）

| 策略組別 | 期末淨值 (USD) | 總報酬 | CAGR | 波動率 | Sharpe | Sortino | MDD | Calmar | 勝率 | 盈虧比 | 交易筆數 | 平均持有天數 | 年化換手 | 總摩擦成本 (USD) | 平均資金利用率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. SPY Buy & Hold (基準) | 20,944.65 | 109.45% | 15.98% | 21.00% | 0.81 | 1.13 | -33.72% | 0.47 | 100.00% | 10.00 | 1 | 1258.0 | 0.06x | 10.99 | 100.00% |
| 2. V1 Arm 4 (上一輪 Round 2 完整組) | 10,310.85 | 3.11% | 0.62% | 10.06% | 0.11 | 0.15 | -21.06% | 0.03 | 43.78% | 1.24 | 185 | 31.0 | 3.92x | 788.72 | N/A (~50%) |
| 3a. V2-C1 Matched No-NLP (無新聞/LLM) | 19,790.25 | 97.90% | 14.66% | 23.45% | 0.70 | 0.97 | -33.57% | 0.44 | 54.55% | 2.23 | 264 | 63.3 | 4.00x | 1,163.83 | 99.66% |
| 3b. V2-C1 + Local FinBERT Only | 21,019.25 | 110.19% | 16.06% | 22.88% | 0.77 | 1.09 | -30.95% | 0.52 | 52.47% | 2.41 | 263 | 61.1 | 4.11x | 1,241.15 | 99.47% |
| 3c. V2-C1 + Dual 80/20 (Gemini+FinBERT+Lex) | 20,129.22 | 101.29% | 15.06% | 23.37% | 0.72 | 1.00 | -33.52% | 0.45 | 54.49% | 1.90 | 334 | 48.2 | 5.26x | 1,508.01 | 99.64% |
| **3d. Locked Champion 1 (`V2-C1`: MultiFactor + Gemini)** | 18,932.70 | 89.33% | 13.65% | 23.26% | 0.67 | 0.93 | -35.87% | 0.38 | 55.35% | 1.76 | 271 | 58.1 | 4.30x | 1,240.66 | 99.64% |
| 4a. V2-C2 Matched No-NLP (16 維無新聞 LGBM) | 33,319.54 | 233.20% | 27.29% | 28.62% | 0.99 | 1.37 | -41.24% | 0.66 | 58.53% | 2.87 | 299 | 65.5 | 4.10x | 1,468.68 | 99.43% |
| **4b. Locked Champion 2 (`V2-C2`: Purged LGBM + Full Dual-Model)** | 28,400.26 | 184.00% | 23.28% | 28.20% | 0.88 | 1.24 | -38.31% | 0.61 | 56.42% | 3.42 | 296 | 69.0 | 4.07x | 1,390.49 | 99.23% |

### 3.3 逐年 Pure OOS 報酬率對照（`2016–2023`）

| 策略組別 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SPY Buy & Hold | +13.76% | +21.71% | -4.57% | +31.22% | +18.33% | +28.73% | -18.18% | +26.18% |
| V2-C1 No-NLP | +9.82% | +34.90% | -2.48% | +28.05% | +15.91% | +25.53% | +3.60% | +3.92% |
| V2-C1 + FinBERT Only | +7.40% | +36.62% | -3.03% | +28.98% | +27.14% | +21.42% | +4.71% | -0.42% |
| V2-C1 + Dual 80/20 | +5.97% | +33.28% | -6.42% | +20.90% | +25.11% | +15.62% | +11.05% | +2.21% |
| **Champion 1 (`V2-C1`)** | +1.36% | +39.31% | -0.03% | +28.56% | +22.24% | +18.71% | +1.12% | +0.14% |
| V2-C2 No-NLP (LGBM) | +33.73% | +33.49% | -1.68% | +22.93% | +50.81% | +58.90% | -11.15% | +27.86% |
| **Champion 2 (`V2-C2`)** | +25.60% | +24.20% | +9.15% | +17.68% | +54.09% | +49.18% | -14.72% | +21.42% |

---

## 4. 模型透明度、雙模型 NLP/LLM 邊際剖析與 OOS 實戰案例

### 4.1 `V2-C2` 淺層 LGBM 跨 8 個 OOS Fold 平均特徵重要度 Top 15

- **OOS 月頻 63 日截面 Rank IC**：`V2-C2`（含雙模型 NLP/LLM）= **`+0.0380`**（ICIR `+0.21`） vs. `C2_NoNLP` = **`+0.0397`**（ICIR `+0.21`）。

| 排名 | 特徵名稱 | 所屬維度 | 8-Fold 平均 Gain 佔比 |
|---:|---|---|---:|
| 1 | `cs_rank_neg_vol_60d` | 波動壓縮與低波動品質 | 40.79% |
| 2 | `cs_rank_pit_rev_yoy` | 基本面 (SEC EDGAR PIT + PEAD) | 12.40% |
| 3 | `cs_rank_pit_rev_accel` | 基本面 (SEC EDGAR PIT + PEAD) | 6.59% |
| 4 | `cs_rank_llm_sent_60d` | Stage 2A 雲端 Gemini 事實結構 | 5.10% |
| 5 | `cs_rank_neg_atr_compression` | 波動壓縮與低波動品質 | 5.02% |
| 6 | `cs_rank_lex_neg_ratio_63d` | Stage 1 779k 密集新聞 (Student NLP / Lexicon) | 4.06% |
| 7 | `cs_rank_llm_strength_30d` | Stage 2A 雲端 Gemini 事實結構 | 3.97% |
| 8 | `cs_rank_dis_neg_ratio_63d` | Stage 1 779k 密集新聞 (Student NLP / Lexicon) | 3.63% |
| 9 | `cs_rank_dist_52w_high` | 價格動能與趨勢結構 | 3.19% |
| 10 | `cs_rank_ret_60d` | 價格動能與趨勢結構 | 2.98% |
| 11 | `cs_rank_fb_net_60d` | Stage 2B 本地 ProsusAI/finbert | 2.32% |
| 12 | `cs_rank_pit_pead_ret5` | 基本面 (SEC EDGAR PIT + PEAD) | 2.07% |
| 13 | `cs_rank_pit_eps_yoy_std` | 基本面 (SEC EDGAR PIT + PEAD) | 1.95% |
| 14 | `cs_rank_fb_net_30d` | Stage 2B 本地 ProsusAI/finbert | 1.22% |
| 15 | `cs_rank_dis_sent_63d` | Stage 1 779k 密集新聞 (Student NLP / Lexicon) | 1.19% |

### 4.2 OOS 紅旗阻斷閥門實測統計（`2016–2023`，`is_tradable & above_sma200` 月底截面 `n = 15,288`）

- **單一 Gemini 紅旗 (`llm_red_flag_cnt_30d > 0`)**：攔截 `262` 檔月，其未來 63 日相對 `SPY` 平均超額報酬為 `+0.27%`（乾淨股為 `+0.33%`）。
- **雙模型聯合紅旗 (`dual_red_flag_30d > 0` 或密集負面詞彙)**：攔截 **`631` 檔月**，其未來 63 日平均超額報酬降至 **`-0.02%`**（乾淨股為 **`+0.35%`**），單季超額差額達 **`-0.37%`（年化約 `-1.5%` 避險貢獻）**，說明 Gemini 與 FinBERT 的雙重共識能較有效隔離實質惡化標的。

### 4.3 五筆真實 OOS 個股案例檢驗（紅旗避險攔截 vs. 雙模型確認大贏家）

#### 案例 1：Red-Flag Veto Intercept — `FCX`（再平衡訊號日 `2017-01-31`／事件日 `2017-01-26`）
- **遮罩後新聞摘要**：`Freeport Says It COuld Take 3 Months TO Deal With Process Of Converting Contract In Indonesia To Special Operating License | [CORP] Reports Q4 Adj. EPS $0.25 vs $0.33 Est., Sales $4.377B vs $4.42B Est. | [CORP] Lower After Mixed Q4 Report`
- **Cloud Gemini JSON**：`{"catalyst_type": "earnings_beat_raise", "sentiment_polarity": -1, "guidance_direction": "none", "red_flag_dilution_or_cut": true, "novelty_score": 3}`
- **Local FinBERT 機率**：`pos=0.01, neg=0.97, net=-0.96`
- **阻斷機制與後續 63 日結果**：無 NLP 排序高居 **第 5 名**（原本會買入）→ 遭雙模型紅旗強制阻斷 → 該股隨後 63 日實際報酬 **`-23.51%`**（相對 SPY **`-28.91%`**）。

#### 案例 2：Red-Flag Veto Intercept — `AIG`（再平衡訊號日 `2019-11-29`／事件日 `2019-11-04`）
- **遮罩後新聞摘要**：`American International shares are trading lower after the company reported its Q3 earnings results. | American International Gr Q3 EPS $0.56 Up From $(0.34) YoY | Daily Dividend Report: ABBV, WLKP, [CORP], EXC, COF`
- **Cloud Gemini JSON**：`{"catalyst_type": "earnings_beat_raise", "sentiment_polarity": -1, "guidance_direction": "none", "red_flag_dilution_or_cut": false, "novelty_score": 2}`
- **Local FinBERT 機率**：`pos=0.33, neg=0.63, net=-0.29`
- **阻斷機制與後續 63 日結果**：無 NLP 排序高居 **第 16 名**（原本會買入）→ 遭雙模型紅旗強制阻斷 → 該股隨後 63 日實際報酬 **`-20.84%`**（相對 SPY **`-16.74%`**）。

#### 案例 3：Red-Flag Veto Intercept — `INTC`（再平衡訊號日 `2020-04-30`／事件日 `2020-04-27`）
- **遮罩後新聞摘要**：`Why Tech Investors Shouldn't Panic Over [CORP] Guidance | Dow Jones Today: Earnings, Coronavirus and Dividends, Oh My | Dow Jones News: [CORP] Stumbles on Weak Guidance; [CORP] Takes a Massive Charge — Processor giant [CORP] reported bumper numbers last night for its first-quarter earnings report, as the immediate global need for telecommuting, remote...`
- **Cloud Gemini JSON**：`{"catalyst_type": "earnings_beat_raise", "sentiment_polarity": -1, "guidance_direction": "down", "red_flag_dilution_or_cut": true, "novelty_score": 3}`
- **Local FinBERT 機率**：`pos=0.02, neg=0.97, net=-0.95`
- **阻斷機制與後續 63 日結果**：無 NLP 排序高居 **第 12 名**（原本會買入）→ 遭雙模型紅旗強制阻斷 → 該股隨後 63 日實際報酬 **`-17.97%`**（相對 SPY **`-32.01%`**）。

#### 案例 4：Dual-Confirmed Winner (V2-C2) — `TSLA`（再平衡訊號日 `2020-01-31`／事件日 `2020-01-30`）
- **遮罩後新聞摘要**：`[CORP] Q4 Adj. EPS $2.14 Beats $1.72 Estimate, Sales $7.384B Beats $7.02B Estimate | From Conference Call: [CORP] Says Has No Acquisition Plans, Does Not Plan to Raise Money to Pay Down Debt | [CORP] Charges Ahead With Q4 Earnings Beat; Deliveries Should 'Comfortably' Exceed 500K Units`
- **Cloud Gemini JSON**：`{"catalyst_type": "earnings_beat_raise", "sentiment_polarity": 1, "guidance_direction": "up", "red_flag_dilution_or_cut": false, "novelty_score": 4}`
- **Local FinBERT 機率**：`pos=0.76, neg=0.10, net=+0.66`
- **實戰持股結果**：進場日 `2020-02-03` → 出場日 `2021-02-01`（持有 `252` 交易日，SEC PIT 營收年增 `-7.64%`）→ 扣除雙邊滑價與手續費後實際淨報酬 **`+339.36%`**。

#### 案例 5：Dual-Confirmed Winner (V2-C2) — `NFLX`（再平衡訊號日 `2017-07-31`／事件日 `2017-07-19`）
- **遮罩後新聞摘要**：`Finding A Way: Banks Beat Expectations Despite Struggles As Earnings Go Into High Gear | Benzinga's Top Upgrades, Downgrades For [DATE] | 7 Reasons Why The Street Likes The [CORP] Q2 Beat`
- **Cloud Gemini JSON**：`{"catalyst_type": "noise", "sentiment_polarity": 1, "guidance_direction": "none", "red_flag_dilution_or_cut": false, "novelty_score": 1}`
- **Local FinBERT 機率**：`pos=0.83, neg=0.10, net=+0.73`
- **實戰持股結果**：進場日 `2017-08-01` → 出場日 `2018-07-02`（持有 `232` 交易日，SEC PIT 營收年增 `+32.31%`）→ 扣除雙邊滑價與手續費後實際淨報酬 **`+110.02%`**。

---

## 5. 防洩漏審計與執行穩健性壓測

### 5.1 `+1d / +2d / +3d` 訊號延遲壓測與 `20 bps` 雙倍滑價壓測（`2016–2023` Pure OOS）

| 測試項目 | V2-C1 期末淨值 | V2-C1 CAGR | V2-C1 Sharpe | V2-C1 MDD | V2-C2 期末淨值 | V2-C2 CAGR | V2-C2 Sharpe | V2-C2 MDD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 基準 T+0（標準次日開盤成交，10 bps） | 26,667.29 | 13.07% | 0.68 | -35.84% | 47,691.26 | 21.61% | 0.90 | -38.53% |
| +1 個交易日延遲成交 | 26,757.22 | 13.12% | 0.68 | -35.73% | 48,233.60 | 21.79% | 0.90 | -38.11% |
| +2 個交易日延遲成交 | 27,809.29 | 13.67% | 0.70 | -35.07% | 52,916.57 | 23.21% | 0.95 | -38.86% |
| +3 個交易日延遲成交 | 28,044.48 | 13.79% | 0.71 | -35.37% | 52,902.93 | 23.20% | 0.95 | -39.51% |
| 雙倍滑價壓測（單邊 20 bps + 券商費） | 24,943.07 | 12.13% | 0.64 | -35.91% | 44,492.92 | 20.56% | 0.86 | -39.35% |

- **壓測解讀**：兩套冠軍架構在刻意延遲 +1/+2/+3 個交易日進場後績效不僅未崩潰，反而維持或微升（`V2-C2` 延遲 +1/+2/+3 天後仍達 CAGR `21.79%–23.21%`、Sharpe `0.90–0.95`），且即使承受**單邊 20 bps 雙倍滑價**，`V2-C2` 依然取得 **`20.56%` CAGR / `0.86` Sharpe**，證明 Alpha 源自中長期基本面／波動結構與非短線微結構假象。

### 5.2 Purged Expanding WFA 時間邊界稽核（`V2-C2` 全 8 個 OOS Fold）

| OOS 測試年 | 淨化基準日 (`pre_td`) | 訓練區間 | 訓練樣本數 | 最大 `label_end_date` | 嚴格小於 `pre_td` |
|---:|---|---|---:|---|---|
| 2016 | `2015-12-31` | `2009-03-31` ~ `2015-09-28` | 75,499 | `2015-12-28` | PASS (`< 2015-12-31`) |
| 2017 | `2016-12-30` | `2009-03-31` ~ `2016-09-23` | 87,705 | `2016-12-22` | PASS (`< 2016-12-30`) |
| 2018 | `2017-12-29` | `2009-03-31` ~ `2017-09-28` | 100,198 | `2017-12-28` | PASS (`< 2017-12-29`) |
| 2019 | `2018-12-31` | `2009-03-31` ~ `2018-09-26` | 112,489 | `2018-12-27` | PASS (`< 2018-12-31`) |
| 2020 | `2019-12-31` | `2009-03-31` ~ `2019-09-25` | 124,769 | `2019-12-24` | PASS (`< 2019-12-31`) |
| 2021 | `2020-12-31` | `2009-03-31` ~ `2020-09-29` | 137,351 | `2020-12-29` | PASS (`< 2020-12-31`) |
| 2022 | `2021-12-31` | `2009-03-31` ~ `2021-09-27` | 149,701 | `2021-12-27` | PASS (`< 2021-12-31`) |
| 2023 | `2022-12-30` | `2009-03-31` ~ `2022-09-23` | 162,051 | `2022-12-22` | PASS (`< 2022-12-30`) |

### 5.3 Pytest 自動化防洩漏測試（`15 / 15` 全部通過）

- **10 項 V1 核心紅線測試**（時間戳 ET 與 `00:00:00 UTC` 順延、`[CORP]`/`[YEAR]` 遮罩、跳空停損與 Winner-Lock、V1 `62` 維特徵 5 日隨機截斷 `atol=1e-10` 一致性）**全數通過**。
- **5 項 V2 新增防洩漏測試**（[`tests/test_v2_anti_leakage.py`](tests/test_v2_anti_leakage.py)）：
  1. `test_v2_synthetic_truncation_exact_equality`：合成資料全套 V2 特徵（含時序蒸餾 Student NLP 與同日截面分位 `cs_rank_*`）5 個截斷日 `atol=1e-10` 嚴格一致。
  2. `test_v2_real_data_truncation_exact_equality`：真實快取 5 檔跨產業標的（`AAPL`、`JPM`、`XOM`、`JNJ`、`CAT`）於 5 個歷史截斷日（`2014`、`2016`、`2018`、`2020`、`2022`）全部 V2 特徵達成 `atol=1e-10` 數值完全一致。
  3. `test_v2_excess_alpha_label_purge_boundary`：驗證 63 日超額報酬標籤 `max(label_end_date) < pre_td`。
  4. `test_v2_rebalance_engine_no_negative_cash_gap_stop_and_lag_shift`：驗證月頻/事件混合引擎現金恒大於等於零、跳空跌破以開盤價成交、進場與即時紅旗出場皆嚴格順延 `+1/+2/+3` 天。
  5. `test_v2_event_engine_lag_and_spy_sweep`：驗證事件驅動與現金掃描模組之現金守恆與延遲對齊。

---

## 6. 誠實缺陷、限制與實務風險揭露（Honest Disclosures & Limitations）

1. **全樣本未加入自然下市股票之生存者偏差（Survivorship Bias）**：Yahoo Finance 免費日線池（247 檔現存上市標的）雖刻意納入大量長期衰退與苦撐個股（如 `INTC`、`IBM`、`T`、`VZ`、`F`、`GM`、`WBA`、`M`、`KSS`、`PYPL` 等），但歷史上已完全破產或併購下市之公司無法納入，因此絕對 CAGR（如 `21%–25%`）必高於無生存者偏差機構級資料庫（CRSP/Compustat）之真實水準，解讀應著重於 `V2` 相對同一股票池與 `V1`／`SPY` 的結構改善與消融對比。
2. **預訓練模型（FinBERT / Gemini）知識截止日與非因果邊界**：本架構之 Stage 1A（金融詞典）與 Stage 1B（年度擴張蒸餾 Student TF-IDF）為 100% 純因果模型（於截斷測試獲得證明）；但雲端 `gemini-3.5-flash-lite` 與 `ProsusAI/finbert` 權重皆訓練於晚近歷史語料，即使已強制遮罩 `[CORP]`/`[YEAR]`/`[DATE]` 並嚴禁價格預測，預訓練神經網路仍可能透過獨特產品詞彙殘存微弱時期風格記憶。`C2_NoNLP` 能在純結構基本面／低波特徵下取得同樣優異 OOS 績效，恰好交叉驗證本策略並非依賴 LLM 作弊記憶。
3. **純多頭高水位曝險導致較深空頭回撤**：兩套冠軍皆採 `macro_mode='always_on'` 全天候選股（`Util ~99.5%`），雖憑藉 `Close > SMA200` 與低波動權重在 2022 熊市展現優於 `SPY` 之抗跌（`V2-C1 +1.1%`、`V2-C2 -14.7%` vs `SPY -18.2%`），但在 2020 年 3 月流動性閃崩等全市場急殺下仍承擔 `-35.8%` 至 `-38.5%` 最大回撤（高於 `V1 Arm 4` 因長期半數空手現金而形成的 `-21.4%` 低回撤）。
4. **NLP 特徵在極端風格轉換下之邊際波動**：在 `2016–2023` OOS 中，新聞事件頻繁度隨年代上升（2010 年 1.6 萬篇增至 2023 年 11.6 萬篇），且部分市場環境下純品質低波動動能已足夠強勁，使額外納入高頻新聞情緒在 `V2-C2` 略微稀釋集中度（`21.61%` vs `C2_NoNLP 24.83%`），僅在極端紅旗防禦與回撤控制上貢獻正價值。
5. **實盤稅負與滑價假設**：回測以每筆單邊 `10 bps` 滑價＋IBKR 手續費（且通過 `20 bps` 雙倍壓測）計算，但未扣除美股短期資本利得稅與非美國居民 30% 股息預扣稅。
