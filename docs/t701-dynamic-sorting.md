# nvblox 持續建圖與 cuMotion 動態避障

[第 15 輪精華影片（01:27）](media/T701_dynamic_highlights.mp4) · [逐件結果](results/attempt-15/final_validation.csv) · [地圖更新](results/attempt-15/updates.csv) · [路徑對照](results/attempt-15/recovery.csv)

**10 件全數入盤，平均落盤 XY 誤差 1.47 mm。** 手臂移動時，nvblox 用頭部深度持續更新地圖。回到待機位後，三相機重建 ESDF，系統複查路徑，必要時由 cuMotion 重新規劃。

| 影片時間 | 場景變化 | 系統反應 |
| --- | --- | --- |
| 00:11 | 新增障礙柱 | 經 3.03 秒模擬時間確認新柱，重新規劃綠方塊的搬運路徑。 |
| 00:47 | Oreo 移動 69.43 mm | 估測位移 69.48 mm，重新產生抓姿並規劃路徑。 |

[本輪模擬](results/attempt-15/validation.json)在手臂移動期間更新地圖 276 次，待機複查 10 次，重新規劃 2 件。任務只處理開場指定的 10 件物品。

## 重現方式

依[環境建置](setup.md)第 4 步執行時加上 `--dynamic`，第 5 步最後改用 `python scripts/package_multi_sorting_review.py --dynamic $run`。
