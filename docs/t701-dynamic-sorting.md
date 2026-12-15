# T701 動態場景取放驗證

[第 15 輪精華影片（87 秒）](media/T701_dynamic_highlights.mp4) · [逐件結果](results/attempt-15/final_validation.csv) · [地圖更新紀錄](results/attempt-15/updates.csv) · [新舊路徑對照](results/attempt-15/recovery.csv)

沿用[十件交錯分類](t701-multi-object-sorting.md)的雙臂、三相機、四盤、兩根灰柱與紅藍干擾方塊。啟用 `--dynamic` 後，在同一次 Isaac Sim 任務中加入兩個外部干擾。每件工作仍由開場的分類清單指派，處理完十件就停止。請勿將此模式用於實機控制。

| 作業期間 | 測試程式對場景的變動 | 應觀察到的結果 |
| --- | --- | --- |
| 左臂提起第一盒 Oreo | 在右側加入一根障礙柱 | 新柱被深度影像建圖，原本會碰撞的搬運路徑被攔下，重新規劃後繼續分類 |
| 右臂提起第二盒樂事 | 外部程式移動尚未抓取的第二盒 Oreo | 重新辨識待取物、估測位姿及生成抓姿，舊抓取計畫失效，重新規劃後入盤 |

[測試程式](../t701_pick/sorting_disturbances.py)只動到指定的未抓取物與場景，保留評估用真值。地圖與重新規劃不接收事件名稱、發生時間、障礙物座標或盒子的移動量。機器人抓取時由 PhysX 模擬摩擦接觸。

## 相機與規劃的更新順序

1. 開場用頭部 FoundationStereo 與原生深度、雙腕深度建圖。FoundationPose 估測已知物件，GraspGen-X 產生抓姿。十件物品均須先通過原生 cuMotion 與 CAD 全路徑預檢。
2. 手臂執行期間，[常駐建圖程序](../t701_pick/live_mapping.py)約每一秒模擬時間送一幀頭部深度給 CUDA nvblox。以量測關節的 URDF 外框及工具端包絡排除機器人和負載，保留桌面上方世界 Z 大於 150 mm 的量測。每三幀開始一個新融合視窗，限制歷史表面殘留。每幀更新 TSDF 與 ESDF，取桌面投影的連通區，從實際表面量測求直立障礙物的保守外框。
3. 連續兩次出現一致的新柱體時，[執行監控程式](../t701_pick/sorting_monitor.py)用新增外框檢查當前動作剩餘路徑。若與正在執行的動作衝突，程式停止模擬。這兩個案例刻意在另一側手臂作業時變更場景，驗證下一件可自動恢復。
4. 每次放置並回待機位後，重新執行 Grounding DINO 和 SAM 2.1。放置複查及待取物件關聯共用同一幀的辨識結果。同類物件按 XY 最小總位移關聯。若待取物件中心相對舊估測偏移超過 15 mm，使用新遮罩、FoundationPose 和 GraspGen-X 重建其抓取候選。若無法關聯待取物件則停止。
5. 回待機時從當下三相機深度建立獨立規劃快照，保留包含桌面射線的工作區。把新的 5 mm ESDF 載入各 cuMotion 世界，核對 SHA-256，替換舊柱體外框。已知物件和盤子仍以幾何模型檢查。舊路徑需通過更新後的完整 CAD 檢查。若有衝突或來源物移位，系統重新求解取放計畫，再執行下一件。
6. [事後驗證](../scripts/evaluate_dynamic_sorting.py)按柱體出現時刻分段檢查機器人及實際攜帶物。以關節路徑雜湊確認執行的是新計畫，並用同一根實際柱體離線比較新舊路徑。

## 第 15 輪整合驗證

本輪使用 [Grounding DINO 與 SAM 2.1](t701-grounded-sam2.md) 搭配持續更新的 nvblox。10 件均提起並放入對應盤，平均落盤 XY 誤差 1.47 mm，最大 1.97 mm。紅、藍方塊均留在原位。

| 精華片段 | 觀測與處理 |
| --- | --- |
| 00:00　影像辨識 | 開場與 10 次放置後合計配對 132/132 次，另有 1 次藍方塊重複偵測，未派工。 |
| 00:11　新增障礙柱 | 經 3.03 秒模擬時間確認新柱。回待機位後載入新 ESDF，舊路徑未執行，第一個綠方塊改走新路徑。 |
| 00:47　移動 Oreo | 第二盒 Oreo 實際移動 69.43 mm，估測 69.48 mm。系統重建 100 組抓姿並重新規劃。 |
| 01:22　完成分類 | 動作中更新地圖 276 次，待機複查 10 次。2 件重新規劃，8 件沿用複查通過的路徑。 |

[驗證紀錄](results/attempt-15/validation.json)包含 2,161 筆執行取樣的檢查結果，未發現負載與障礙柱重疊。[影片剪輯紀錄](results/attempt-15/highlight.json)列出各段的原始影格與 SHA-256。以下第 14 輪的時間對應當輪完整錄影。

## 第 13、14 輪的實測結果

第 13 輪完成兩件後，在右臂搬運第一個綠方塊時停止。新柱所在的 ESDF 取樣已從 +115.43 mm 變成 −5.00 mm，但柱頂只有 19 個表面體素，高度跨度只有 5 mm。外框篩選漏掉細柱，沿用的舊路徑有 5 筆負載與柱體重疊的取樣。[失敗診斷](../scripts/review_missed_obstacle.py)可從原始深度查到 748 個柱身量測點。第 14 輪改為[用相鄰深度點交叉核對柱身](../scripts/surface_support.py)，再決定外框與路徑是否有效。

| 第 14 輪完整影片 | 觀測與決策 | 驗證結果 |
| --- | --- | --- |
| 00:50 新增柱體 | 3.03 秒模擬時間後確認柱體。待機時載入更新的 ESDF，拒絕綠方塊原路徑 | 搬運 TCP 最高點由 243.49 升至 279.06 mm。新路徑的負載與柱體間距在 23 筆搬運取樣中至少 15.43 mm |
| 02:25 移動第二盒 Oreo | 實際位移 69.43 mm，估測位移 69.46 mm。重新產生 100 組候選 | 新位置 XYZ 誤差 0.34 mm，使用新路徑完成抓取，落盤 XY 誤差 1.12 mm |
| 05:33 完成 | 動作中更新地圖 276 次，待機時三相機複查 10 次。重新規劃 2 件，另外 8 件複查通過 | 10 件均提起及正確入盤，落盤 XY 平均誤差 1.53 mm，最大 1.93 mm。紅、藍方塊位移均為 0 mm |

兩次重新規劃的主機耗時分別為 51.63 秒與 43.28 秒。Oreo 另花 11.94 秒重估姿態、10.19 秒產生抓姿。錄影依模擬時間播放。事後檢查共 2,160 筆執行取樣，未發現負載與柱體重疊。這些數字來自單輪模擬。

## 感知、抓取和派工各做什麼

- 先前的執行器只在開場建圖，後續的相機影像沒有再送入 nvblox。現在動作中會持續更新地圖，待機時才把三視角的規劃快照交給 cuMotion。
- 第 13、14 輪使用舊版 RGB-D 分類與連通性分割。現在[偵測與分割](t701-grounded-sam2.md)改由 Grounding DINO 和 SAM 2.1 處理，不會回退到舊分類器。新增商品仍要驗證品牌辨識、FoundationPose 的物件尺寸與放置位置。
- 第 14 輪十件都選中 GraspGen-X 的 OBB 候選。這些抓姿依當下點雲的有向外框產生，[排序程式](../t701_pick/snack_plan.py)另給 OBB 加 0.20 分。使用[離線篩選程式](../scripts/evaluate_grasp_screening.py)重算第 12 輪，在角度、寬度與接觸位置篩選後，OBB 剩 50 組，diffusion 剩 4 組。取消加分時，逆運動學檢查前仍有 9 件由 OBB 排第一。預存 YAML 也能隨物件姿態轉換抓姿。本次未執行 YAML 對照，無法據此比較兩者成功率。
- [物件關聯](../t701_pick/dynamic_sorting.py)只更新既有待取編號。移動第二盒 Oreo 會使舊計畫失效。額外放一盒或把已入盤的盒子放回桌面，都不會自動建立新任務。

若要連續補料，可在現有 Python 執行器上層加入 [py_trees 行為樹](https://py-trees.readthedocs.io/en/devel/trees.html)。每次放完或閒置時重掃取料區，排除盤內與已派工物件，確認新物件穩定可見、有空盤位後建立任務，沒有工作時等待下一次觀測。這是後續設計，第 14 輪仍使用固定清單。行為樹本身可在 Python 內驅動，[NVIDIA Isaac ROS 參考實作](https://nvidia-isaac-ros.github.io/v/release-4.6/concepts/manipulation/orchestration.html)另有 ROS 介面。

## 重現方式

先依[環境說明](setup.md)準備 SDK 模擬服務、Isaac Sim、cuMotion 與 WSL 模型，使用全新輪次目錄。若需更新自動產生的執行器，先編輯 `scripts/build_multi_runner.py`，在沒有展示執行時重新產生。

```powershell
$trial = 'outputs/multi-object-sorting/attempt-XX'
$env:T701_SDK_PORT = '18712'
$env:T701_HOST_PYTHON = (Get-Command python).Source
$env:PYTHONNOUSERSITE = '1'
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s scripts/run_multi_object_sorting.py --dynamic --headless --output $trial
Remove-Item Env:PYTHONNOUSERSITE
python scripts/evaluate_multi_perception.py $trial
python scripts/evaluate_multi_avoidance.py $trial
python scripts/polish_multi_sorting_video.py $trial
python scripts/package_multi_sorting_review.py --dynamic $trial
```

完整影片留在輪次目錄。`dynamic-review-XX/review.html` 提供精華、原片跳轉及 CSV／JSON。原始深度、每次三視角建圖與告警快照放在 `fusion/`。一般動作幀只保存最新工作檔及每次更新的時間、雜湊、觀測體素數與障礙外框紀錄。失敗輪次保留原始影片與停止原因。

## 適用範圍

- nvblox 用於觀測立柱。餅乾盒的身分、位置與遮罩由相機分類及 FoundationPose 處理。沒有持續逐幀執行所有物件的 FoundationPose。
- 已驗證的場景使用水平桌面、直立柱體、已知包裝與可見物件。低矮異物、高速切入、物件完全遮擋、同類物件互換位置與跨臂搬移都需要另外驗證。
- 模擬在推論、地圖更新與重新規劃時暫停。錄影時間與主機處理耗時分開記錄。未觀測體素沿用 +1 m，取樣檢查無法保證實機即時避碰。
- 軌跡失效後會自動重新規劃。若新解仍不合格、失去必要觀測或當前動作有衝突，系統會停止並保留紀錄。
