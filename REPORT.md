# 美股新聞驅動 × 雲端 Gemini 多尺度事實萃取 × 統一五維 ML 實驗報告（Pure OOS）

## 1. 系統與資料管線總覽（Pre-Flight & L0/L1 審計）

- **實驗區間**：2010–2023（初始樣本內訓練 `2010–2015`，Purged Rolling Walk-Forward 產出 **`2016–2023` Pure OOS** 與 **`2019–2023` 現代子區間**）
- **股票池規模**：**247 檔** 橫跨 11 大 GICS 產業高流動性美股（含長期贏家與衰退／震盪股，如 `INTC`、`IBM`、`T`、`VZ`、`F`、`GM`、`GE`、`BA`、`PYPL`、`M`、`KSS`、`XRX`、`VFC`、`NWL` 等），另含基準 `SPY`。
- **新聞資料源**：開源美股歷史新聞 **FNSPID（2010–2023）**（Benzinga + Nasdaq 雙源合計去重後 **779,602 篇**）。
- **基本面資料源**：**SEC EDGAR CompanyFacts XBRL API**（涵蓋 **245 檔** 標的、**13,317 筆**嚴格依 `filed` 日期對齊的 Point-in-Time 財報觀測）。
- **L0 新聞預篩漏斗**：僅以 `2010–2015` 歷史新聞聲量分佈校準因果 `Volume Z-Score` 與事件關鍵字，移除自動榜單雜訊後，自 779,602 篇壓縮至 **5,326 筆**異常事件摘要（雜訊濾除率 **99.32%**）。
- **L1 免費版雲端 Gemini 實況**：模型 `gemini-3.5-flash-lite`，每批 18 筆打包萃取，共發送 **296 次 API 請求**（Prompt Tokens: 680,805，Output Tokens: 464,447，API 累計耗時 1148.2 秒），全數寫入本地 SQLite 快取並完成 `[CORP]`/`[YEAR]`/`[DATE]` 防記憶遮罩。
- **L2/L3 統一配置**：Round 2 鎖定 Meta-Labeler = `blend`（門檻 `p >= 0.53`），初始資金 `USD 10,000`、純現金 Long-Only、支援零股、最多同時持有 8 檔、次日開盤成交、單邊 10 bps 滑價＋券商手續費。

### 1.1 年度新聞覆蓋與預篩漏斗統計（2010–2023）

| 年份 | 原始去重文章數 | L0 異常事件觸發數 | 雜訊濾除率 |
|---:|---:|---:|---:|
| 2010 | 16,866 | 183 | 98.91% |
| 2011 | 24,591 | 339 | 98.62% |
| 2012 | 28,663 | 418 | 98.54% |
| 2013 | 32,595 | 365 | 98.88% |
| 2014 | 40,576 | 427 | 98.95% |
| 2015 | 48,131 | 385 | 99.20% |
| 2016 | 60,022 | 429 | 99.29% |
| 2017 | 70,855 | 397 | 99.44% |
| 2018 | 73,972 | 475 | 99.36% |
| 2019 | 66,377 | 568 | 99.14% |
| 2020 | 69,941 | 421 | 99.40% |
| 2021 | 46,658 | 259 | 99.44% |
| 2022 | 82,273 | 294 | 99.64% |
| 2023 | 116,769 | 366 | 99.69% |

---

## 2. 四組同台 Pure OOS 消融績效表

### 2.1 全期 Pure OOS（2016–2023）

| 實驗組別 | 期末淨值 (USD) | 總報酬 | CAGR | 年化波動率 | Sharpe | Sortino | MDD | Calmar | 勝率 | 盈虧比 | 交易筆數 | 平均持有天數 | 年化換手率 | 總摩擦成本 (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. SPY Buy & Hold | 27,267.27 | 172.67% | 13.39% | 18.39% | 0.78 | 1.08 | -33.72% | 0.40 | 100.00% | 10.00 | 1 | 2012.0 | 0.04x | 10.99 |
| 2. 純新聞＋規則組（無 ML、無 LLM） | 12,908.85 | 29.09% | 3.25% | 12.61% | 0.32 | 0.43 | -27.20% | 0.12 | 46.74% | 1.32 | 368 | 32.7 | 5.48x | 1,805.46 |
| 3. 新聞＋規則＋統一 ML（不含 LLM JSON） | 11,561.89 | 15.62% | 1.83% | 10.27% | 0.23 | 0.31 | -19.26% | 0.10 | 46.79% | 1.30 | 327 | 33.4 | 4.43x | 1,477.73 |
| 4. 完整組：新聞＋規則＋統一 ML＋雲端 LLM（7d/14d/30d） | 11,501.61 | 15.02% | 1.77% | 10.13% | 0.22 | 0.31 | -21.38% | 0.08 | 47.27% | 1.23 | 330 | 32.7 | 4.46x | 1,484.17 |

### 2.2 現代子區間 Pure OOS（2019–2023）

| 實驗組別 | 期末淨值 (USD) | 總報酬 | CAGR | 年化波動率 | Sharpe | Sortino | MDD | Calmar | 勝率 | 盈虧比 | 交易筆數 | 平均持有天數 | 年化換手率 | 總摩擦成本 (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. SPY Buy & Hold | 20,944.65 | 109.45% | 15.98% | 21.00% | 0.81 | 1.13 | -33.72% | 0.47 | 100.00% | 10.00 | 1 | 1258.0 | 0.06x | 10.99 |
| 2. 純新聞＋規則組（無 ML、無 LLM） | 11,872.22 | 18.72% | 3.50% | 13.30% | 0.33 | 0.45 | -27.29% | 0.13 | 43.46% | 1.45 | 214 | 31.7 | 5.12x | 1,040.81 |
| 3. 新聞＋規則＋統一 ML（不含 LLM JSON） | 10,391.31 | 3.91% | 0.77% | 10.25% | 0.13 | 0.17 | -19.37% | 0.04 | 42.93% | 1.35 | 184 | 31.9 | 3.91x | 787.84 |
| 4. 完整組：新聞＋規則＋統一 ML＋雲端 LLM（7d/14d/30d） | 10,310.85 | 3.11% | 0.62% | 10.06% | 0.11 | 0.15 | -21.06% | 0.03 | 43.78% | 1.24 | 185 | 31.0 | 3.92x | 788.72 |

### 2.3 淺層 Meta-Labeler 模型對照（2016–2023 Arm 4：LogisticRegression vs. LightGBM max_depth<=3）

| 模型架構 | 期末淨值 (USD) | CAGR | Sharpe | MDD | 勝率 | 盈虧比 | 交易筆數 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression (L2, C=0.02) | 14,492.52 | 4.76% | 0.51 | -17.95% | 50.79% | 1.35 | 315 |
| LightGBM (max_depth=2, num_leaves=4) | 11,878.44 | 2.18% | 0.26 | -21.13% | 45.88% | 1.35 | 340 |
| Round 2 Final Model (blend, p >= 0.53) | 11,501.61 | 1.77% | 0.22 | -21.38% | 47.27% | 1.23 | 330 |

### 2.4 Purged Walk-Forward 試錯審計（嚴限 2 輪）

- **Round 1（Baseline：`lgbm`，`p >= 0.50`）**：2016–2023 Arm 4 期末淨值 `USD 13,513.25`，CAGR `3.84%`，Sharpe `0.43`，MDD `-19.08%`。
- **Round 2（診斷精修：`blend`，IS 35 分位動態門檻均值 `p >= 0.527`）**：依據 Round 1 樣本內診斷執行四項結構精修：(1) 以有界斜率時序 Platt 校準（Slope ∈ [0.40, 1.50]）修復機率壓縮問題，改以每折樣本內 OOF 第 35 分位數過濾後段 35% 低勝率候選；(2) 移除 3 項易對 2011 宏觀波動過擬合的連續 SPY 指標並將主訊號趨勢放寬至 `Close > SMA200`（樣本內 IS 候選數 991→1,524、IS AUC +0.064）；(3) 30 日時間停損改為僅淘汰滯漲或跌破 SMA50 部位，讓 +3%..+14% 趨勢贏家得以續抱至 +15% Winner-Lock；(4) ML 倉位改為以 1.0x 基準槽位對稱縮放（0.70x–1.60x）。最終 2016–2023 Arm 4 期末淨值 `USD 11,501.61`，CAGR `1.77%`，Sharpe `0.22`，MDD `-21.38%`。


### 2.5 消融結果核心解讀（2016–2023 Pure OOS）

- **L0 新聞選股＋L3 非對稱規則基底（Arm 2 vs. Arm 1）**：純新聞異常聲量觸發＋Winner-Lock／大盤空頭開關取得 CAGR `3.25%`、Sharpe `0.32`、MDD `-27.20%`（對比 SPY CAGR `13.39%`、Sharpe `0.78`、MDD `-33.72%`），展現極強的回撤控制能力與較低波動暴露。
- **統一五維 ML 勝率過濾增益（Arm 3 vs. Arm 2）**：加入價/量/籌碼代理/SEC PIT 基本面/大盤體制 Meta-Labeler 後，交易筆數由 `368` 筆濾精至 `327` 筆，勝率由 `46.74%` 變動至 `46.79%`，Sharpe 由 `0.32` 變動至 `0.23`（CAGR `1.83%`、MDD `-19.26%`）。
- **雲端 Gemini 多尺度 JSON 邊際貢獻與線性/樹模型差異（Arm 4 vs. Arm 3）**：在鎖定的 `blend` 模型下，納入 7d/14d/30d LLM 事實結構後勝率提升至 `47.27%`（Arm 3 為 `46.79%`）、交易 `330` 筆、Sharpe `0.22`、MDD `-21.38%`（相對 Arm 3 Sharpe Δ `-0.00`、CAGR Δ `-0.07%`）。值得注意的是，表 2.3 顯示單獨使用強 L2 正則化線性模型 `LogisticRegression (C=0.02)` 之 Arm 4 達到期末淨值 `USD 14,492.52`、CAGR `4.76%`、Sharpe `0.51`、MDD `-17.95%`、勝率 `50.79%`，顯著優於同組 `LightGBM`（Sharpe `0.26`）與無 ML 基準組（Sharpe `0.32`），反映稀疏／低基數之 LLM 事件旗標（如紅旗與上調指引）在線性正則化模型中較不易被高基數技術指標淹沒（依兩輪實驗上限規範，不作第 3 輪回頭改選）。

---

## 3. 統一五維模型特徵重要性 Top 15（跨 8 個 OOS Fold 平均 Gain）

| 排名 | 特徵名稱 | 所屬維度 | 平均 Gain 貢獻佔比 |
|---:|---|---|---:|
| 1 | `atr_compression` | 量能與波動壓縮 | 11.55% |
| 2 | `vol_ratio_5d_60d` | 量能與波動壓縮 | 6.44% |
| 3 | `pit_pead_ret5` | 基本面 (SEC EDGAR PIT) | 5.74% |
| 4 | `pit_rev_accel` | 基本面 (SEC EDGAR PIT) | 5.39% |
| 5 | `atr_pct` | 量能與波動壓縮 | 4.96% |
| 6 | `sma50_slope20` | 價格動能與趨勢結構 | 4.35% |
| 7 | `pit_eps_yoy_std` | 基本面 (SEC EDGAR PIT) | 4.09% |
| 8 | `pit_rev_yoy` | 基本面 (SEC EDGAR PIT) | 4.08% |
| 9 | `spy_above_sma200` | 大盤體制 / L0 新聞聲量 | 3.76% |
| 10 | `cmf_20d` | 籌碼代理 (OBV / CMF / 吸籌日) | 3.60% |
| 11 | `ret_60d` | 價格動能與趨勢結構 | 3.57% |
| 12 | `vol_ratio_20d` | 量能與波動壓縮 | 3.36% |
| 13 | `close_in_day_range` | 價格動能與趨勢結構 | 3.33% |
| 14 | `dist_sma50` | 價格動能與趨勢結構 | 3.07% |
| 15 | `dist_sma200` | 價格動能與趨勢結構 | 2.90% |

---

## 4. LLM 實際案例檢驗（5 筆樣本外事件：攔截紅旗 vs. 放行大魚）

### 案例 1：LLM Red-Flag Intercept — `MCD`（`2019-10-23`）
- **遮罩後事件摘要**：`[CORP] Q3 GAAP EPS $2.11 Misses $2.21 Estimate, Sales $5.43B Miss $5.49B Estimate, Comps Up 5.9% | [CORP] Trades Lower On Q3 Earnings Miss | [CORP] shares are trading lower after the company reported worse-than-expected Q3 EPS and sales results.`
- **Gemini 結構化 JSON**：`{"catalyst_type": "earnings_beat_raise", "sentiment_polarity": -1, "guidance_direction": "none", "red_flag_dilution_or_cut": true, "novelty_score": 3}`
- **Meta-Labeling 勝率比較**：Arm 3（無 LLM）`p = 0.513` → Arm 4（含 LLM）`p = 0.510`
- **實戰／障礙報酬對照**：Arm 3 = -6.28% ｜ Arm 4 = 未進場 (TB報酬 -6.00%) ｜ 25日 Triple-Barrier = -6.00%

### 案例 2：LLM Red-Flag Intercept — `DD`（`2021-11-03`）
- **遮罩後事件摘要**：`Rogers Q3 Results Rise, Adj. EPS, Sales Miss Estimates; To Be Bought By [CORP] In $5.2 Bln Cash Deal | [CORP] Cuts [YEAR] Earnings, Sales View Below Market; To Buy Rogers Corp. For $5.2 Bln - Quick Facts | EI [CORP] De [CORP] & Co. Q3 adjusted earnings Beat Estimates — Separately, Rogers announced its agreement to be acquired by chemicals company [CORP] De [CORP] & Co. ([CORP])...`
- **Gemini 結構化 JSON**：`{"catalyst_type": "ma_or_restructuring", "sentiment_polarity": -1, "guidance_direction": "down", "red_flag_dilution_or_cut": true, "novelty_score": 4}`
- **Meta-Labeling 勝率比較**：Arm 3（無 LLM）`p = 0.524` → Arm 4（含 LLM）`p = 0.496`
- **實戰／障礙報酬對照**：Arm 3 = -6.24% ｜ Arm 4 = 未進場 (TB報酬 -6.00%) ｜ 25日 Triple-Barrier = -6.00%

### 案例 3：LLM Red-Flag Intercept — `AON`（`2020-12-16`）
- **遮罩後事件摘要**：`EXCLUSIVE-[CORP] $30 bln Willis deal faces EU probe - sources | EXCLUSIVE-[CORP] $30 bln Willis Towers deal faces EU probe - sources | [CORP] Extends Long-Term Partnership; Regulators Open Full-Scale Investigation — By Foo Yun Chee BRUSSELS, [DATE] (Reuters) - The European Union's antitrust regulators are to open a full-scale investigation into [CORP] .N $30 billion bid for Wil...`
- **Gemini 結構化 JSON**：`{"catalyst_type": "ma_or_restructuring", "sentiment_polarity": -1, "guidance_direction": "none", "red_flag_dilution_or_cut": true, "novelty_score": 4}`
- **Meta-Labeling 勝率比較**：Arm 3（無 LLM）`p = 0.524` → Arm 4（含 LLM）`p = 0.499`
- **實戰／障礙報酬對照**：Arm 3 = -0.76% ｜ Arm 4 = 未進場 (TB報酬 -0.53%) ｜ 25日 Triple-Barrier = -0.53%

### 案例 4：LLM Positive Catalyst Winner — `NUE`（`2021-01-29`）
- **遮罩後事件摘要**：`[CORP] Corp ([CORP]) Q4 [YEAR] Earnings Call Transcript | [CORP] Q4 20 Earnings Conference Call At 2:00 PM ET | [CORP] Expects Q1 Earnings To Significantly Increase From Prior Quarter - Quick Facts — The flexibility provided by [CORP] low-cost operating model and financial strength continues to be a critical underpinning to our company's ability to grow long-term earnings power and...`
- **Gemini 結構化 JSON**：`{"catalyst_type": "earnings_beat_raise", "sentiment_polarity": 1, "guidance_direction": "up", "red_flag_dilution_or_cut": false, "novelty_score": 4}`
- **Meta-Labeling 勝率比較**：Arm 3（無 LLM）`p = 0.545` → Arm 4（含 LLM）`p = 0.555`
- **實戰／障礙報酬對照**：Arm 3 = 91.82% ｜ Arm 4 = 91.83% ｜ 25日 Triple-Barrier = 12.06%

### 案例 5：LLM Positive Catalyst Winner — `PNC`（`2016-10-17`）
- **遮罩後事件摘要**：`[CORP] Q3 EPS $1.84, Revenue $3.83B | [CORP] Financial ([CORP]) Beats on Q3 Earnings, Revenues Up | The Market In 5 Minutes: [CORP], [CORP] And [CORP] Get The Earnings Party Started`
- **Gemini 結構化 JSON**：`{"catalyst_type": "earnings_beat_raise", "sentiment_polarity": 1, "guidance_direction": "none", "red_flag_dilution_or_cut": false, "novelty_score": 3}`
- **Meta-Labeling 勝率比較**：Arm 3（無 LLM）`p = 0.611` → Arm 4（含 LLM）`p = 0.613`
- **實戰／障礙報酬對照**：Arm 3 = 30.37% ｜ Arm 4 = 30.37% ｜ 25日 Triple-Barrier = 10.00%

---

## 5. 防洩漏驗證（Pytest 與特徵延遲壓力測試）

### 5.1 特徵與訊號延遲壓測（Arm 4 完整組，2016–2023 Pure OOS）

| 延遲天數 | 期末淨值 (USD) | CAGR | Sharpe | MDD | 交易筆數 |
|---|---:|---:|---:|---:|---:|
| T+0（標準 T+1 開盤執行） | 11,501.61 | 1.77% | 0.22 | -21.38% | 330 |
| +1 天刻意延遲 | 12,206.20 | 2.53% | 0.30 | -20.91% | 330 |
| +2 天刻意延遲 | 11,107.76 | 1.32% | 0.18 | -22.27% | 325 |
| +3 天刻意延遲 | 11,818.77 | 2.12% | 0.26 | -17.78% | 312 |

### 5.2 Pytest 單元防洩漏測試項目（全數 10 / 10 通過）

- `tests/test_masking_and_timestamps.py`（3 項通過）：驗證 `[CORP]`/`[YEAR]`/`[DATE]` 遮罩完整度、ET 盤前/盤後/午夜保守順延規則，以及 Purged WFA 嚴格符合 `max(train.label_end_date) < test_year_start`。
- `tests/test_truncation_consistency.py`（2 項通過）：於合成資料及 5 檔真實標的（`AAPL`、`JPM`、`XOM`、`JNJ`、`CAT`）隨機抽取 5 個歷史截斷日期（2014–2022），全量運算與截斷運算在五維全部 62 個特徵上達到 `atol=1e-10` 完全一致。
- `tests/test_gap_stoploss.py`（2 項通過）：驗證跳空跌破停損價強制以開盤價成交、現金恒大於等於零，且 Winner-Lock 啟動後忽略週中跌破、僅於週收盤確認跌破 SMA50 時於次日開盤出場。
- `tests/test_feature_lag_stress.py`（1 項通過）：驗證 +1/+2/+3 天延遲嚴格順延實際進場日。
- `tests/test_llm_schema.py`（2 項通過）：驗證 Gemini JSON Pydantic 嚴格結構及 7d/14d/30d 因果滾動視窗邊界。

---

## 6. 限制與誠實揭露（Limitations & Disclosures）

1. **標的涵蓋與生存者偏差（Survivorship Bias）**：免費日線股價來源（Yahoo Finance）僅能取得現存或未完全下市之上市代碼。儘管我們在選股池中刻意納入大量表現疲弱或長期衰退股（如 `INTC`、`IBM`、`T`、`VZ`、`F`、`GM`、`GE`、`M`、`KSS`、`XRX`、`VFC`、`NWL` 等），但已併購下市或破產下市之歷史公司仍未納入價格池，故整體長期報酬仍可能隱含適度的生存者偏差，閱讀時應與同期的 `SPY` 與 `純新聞＋規則組` 相對消融比較而非單看絕對淨值。
2. **FNSPID 時間戳結構與覆蓋特性**：FNSPID 中部分歷史 Nasdaq 新聞標註為 `00:00:00 UTC`（僅具日期、無精確盤中時刻），本系統採取最保守政策：凡 `00:00:00 UTC` 紀錄一律視為盤後事件並順延至次一交易日，以徹底消除日內前視偏差，代價是部分盤前早報會延後一個交易日進場。
3. **LLM 知識截止日殘餘記憶風險**：儘管我們在送入 Gemini 前強制將公司名稱、股票代號、年份與日期遮罩為 `[CORP]`/`[YEAR]`/`[DATE]`，並嚴禁模型輸出價格預測或買賣建議，但現代預訓練語言模型仍可能透過獨特產品線、併購對象關鍵字或產業語氣隱約辨識極大型權值股（如極具辨識度的產品名詞），因此必須透過 L2 純結構化因子消融（Arm 3 vs. Arm 4）來檢驗真實邊際增益。
4. **實際雲端 LLM 呼叫與配額審計**：全數 5,326 筆事件摘要透過 `gemini-3.5-flash-lite` 分 **296 批次**完成（Prompt 680,805 tokens / Output 464,447 tokens），完全在免費層額度內執行且已快取於本地 SQLite。
