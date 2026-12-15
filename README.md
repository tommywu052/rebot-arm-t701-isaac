# T701 雙臂視覺抓取與避障｜NVIDIA Isaac Sim

## 最新更新｜水瓶點雲抓取與 Oreo 混合取放

| [橫躺水瓶入籃 · 3 分 13 秒](docs/media/t701-bottle-grasp.mp4) | [水瓶與 Oreo 同盤 · 1 分 06 秒](docs/media/t701-bottle-oreo-mixed.mp4) |
| --- | --- |
| [![從頭部 RGB-D 取得水瓶點雲](docs/media/t701-bottle-grasp.jpg)](docs/media/t701-bottle-grasp.mp4) | [![右臂將 Oreo 放到水瓶旁](docs/media/t701-bottle-oreo-mixed.jpg)](docs/media/t701-bottle-oreo-mixed.mp4) |
| **水瓶無需預建 Mesh**。從 D435i 深度與 SAM 2.1 遮罩重建點雲，搭配 GraspGen-X 與 cuMotion。5 次成功入籃，涵蓋正負角度及 ±90° 邊界。 | 水瓶使用點雲，Oreo 保留 FoundationPose。右臂先放水瓶再放 Oreo，成功試次的落點誤差分別為 **1.96 mm** 與 **0.90 mm**。 |

兩支影片均有中文解說。9 次開發試驗中，6 次完成取放，3 次在動作前中止。[流程與重現方式](docs/t701-bottle-grasp.md) · [全部試次](docs/results/bottle/validation.csv) · [IK 對照](docs/results/bottle/ik-comparison.csv)

## 前次更新｜物件辨識與動態避障

- **[Grounding DINO ＋ SAM 2.1](docs/t701-grounded-sam2.md)** 取代原本的顏色分類與深度連通性分割。從頭部 RGB 偵測物件、產生逐件遮罩，再交給 FoundationPose 估算 6DoF 姿態。
- **[nvblox 持續更新](docs/t701-dynamic-sorting.md)** 啟用 `--dynamic` 後，手臂移動時約每隔 1 秒模擬時間用頭部深度更新地圖。回到待機位後，三相機重建 ESDF，系統複查路徑，必要時由 cuMotion 重新規劃。
- **[第 15 輪動態展示（87 秒）](docs/media/T701_dynamic_highlights.mp4)** 中途新增障礙柱、移動一盒 Oreo，系統重新規劃 2 件，**10/10 入盤**，平均落盤 XY 誤差 1.47 mm。[驗證數據](docs/results/attempt-15/validation.json)

## 專案概覽

T701 在 NVIDIA Isaac Sim 中以頭部 D435i 和雙腕 D405 取像，整合 FoundationStereo、FoundationPose、GraspGen-X、nvblox 與 cuMotion，完成雙臂取放。

[第 11 輪靜態展示（60 秒）](docs/media/t701-sorting.mp4) · [環境建置](docs/setup.md) · [十件分類流程](docs/t701-multi-object-sorting.md)

[![右臂夾起樂事盒，繞過灰柱放入橘盤](docs/media/grasp.webp)](docs/media/t701-sorting.mp4)

## 01　從三相機取像到選定抓法

![頭部定位、雙腕補充深度，抓取姿態與地圖送入 cuMotion，放置後重新觀測](docs/media/pipeline.svg)

| FoundationStereo · 雙目估深 | FoundationPose · 6DoF 定位 |
| --- | --- |
| ![桌面深度](docs/media/depth.jpg) | ![12 件物品的外框與座標軸](docs/media/pose.jpg) |
| 從頭部左右影像估算深度 | 用深度、遮罩和物件模型估算位置與方向 |

| GraspGen-X · 抓取候選 | 選定工具中心點（TCP） |
| --- | --- |
| ![樂事盒上的夾爪候選姿態](docs/media/candidates.jpg) | ![黃色接近方向與青色搬運路徑](docs/media/selected.jpg) |
| 每件保留 100 組候選，顯示評分最高的 12 組 | 檢查夾爪開口、取放兩端可達性與全程碰撞 |

## 02　nvblox 建圖與 cuMotion 避障

![左為三相機 RGB-D 點雲，右為灰柱表面與周圍的距離場](docs/media/nvblox.png)

| 步驟 | 用法 |
| --- | --- |
| [Python 前處理](scripts/run_nvblox_mapping.py) | 建圖前濾除機器人、已知物件與盤子的深度，另以幾何模型檢查碰撞 |
| [nvblox](scripts/run_nvblox_mapping.py) | 融合三相機深度，重建表面（TSDF）與 5 mm 距離場（ESDF） |
| [cuMotion](t701_pick/native_esdf.py) | 結合距離場、灰柱外框與負載幾何，規劃搬運路徑 |

右臂搬運第三盒樂事時，沿青色路徑繞過灰柱。紅色虛線是未執行的直線對照。[40 個 TCP 取樣點](docs/results/attempt-11/chips_03_tcp.csv)中有 22 個超出網格，全程另用 CAD 檢查碰撞。

![樂事盒搬運俯視圖，斜線區在 ESDF 網格外](docs/media/chips-03-path.svg)

**第 12 輪雙臂優化**　接近與搬運時，cuMotion 將活動臂 J1–J7 各自的起終點角度區間向兩端各擴 [0.18 rad（實測選定）](docs/t701-multi-object-sorting.md#雙臂接近與搬運)，保留關節極限與避障檢查。兩輪均 10/10 入盤，20 段 TCP 規劃總長從 16.05 m 降至 5.36 m（[縮短 66.6%](docs/results/comparison-11-12/summary.csv)）。[前後對照影片](docs/media/t701-cumotion-comparison.mp4)

## 03　分類結果

第 11 輪使用靜態障礙物與當時的自訂辨識程式。每次放盤後，系統用 FoundationPose 更新物件位置，再檢查下一件的路徑。

| 起始 · 12 件混放 | 結束 · 10 件入盤，2 件留桌 |
| --- | --- |
| ![混放的餅乾盒與方塊](docs/media/initial.png) | ![四盤分類完成，紅藍方塊留桌](docs/media/final.png) |

| 檢查項目 | 第 11 輪結果 | 數據 |
| --- | --- | --- |
| 提起並完整入盤 | Oreo 3/3、樂事 3/3、黃色 2/2、綠色 2/2 | [逐件 CSV](docs/results/attempt-11/final_validation.csv) |
| 落盤 XY 誤差 | 平均 **1.671 mm**，最大 2.292 mm | [摘要](docs/results/attempt-11/summary.json) |
| 初始姿態平均誤差 | 位置 1.009 mm，對稱修正後角度 0.751° | [姿態](docs/results/attempt-11/perception_validation.csv) |
| 紅、藍方塊位移 | 各 0 mm | [位移](docs/results/attempt-11/distractors.csv) |
| 灰柱建圖 | 兩柱均在量測外框內，中心誤差約 3.54 mm | [外框](docs/results/attempt-11/mapping_validation.csv) |
| 避障檢查 | 2,112 筆機器人與負載取樣通過 | [紀錄](docs/results/attempt-11/summary.json) |
| 離線對照 | 10 段關節直線插值中有 4 段穿過障礙外框，均未執行 | [對照](docs/results/attempt-11/avoidance_comparison.csv) |

[雙盒分類](docs/t701-vision-sorting.md) · [交替堆疊](docs/t701-snack-stacking.md) · [方塊與 GR00T](docs/t701-baselines.md) · [ROS 2 / MoveIt](ros2_ws/README.md) · [T701 技能](skills/)
