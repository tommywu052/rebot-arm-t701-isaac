# T701 交錯多物件分類

[展示影片與驗證摘要](../README.md) · [環境建置](setup.md) · [動態更新與干擾測試](t701-dynamic-sorting.md) · [第 11 輪逐件資料](results/attempt-11/final_validation.csv) · [第 12 輪逐件資料](results/attempt-12/final_validation.csv)

桌面共有 12 件物品，Oreo 與樂事各 3 盒、黃與綠方塊各 2 個、紅與藍方塊各 1 個。餅乾與方塊交錯排列。只有 Oreo、樂事、黃、綠四個分類盤；紅、藍方塊是桌面干擾物，沒有對應盤，也不能被抓取或推離原位。

```mermaid
flowchart LR
  H[頭部 D435i 類型虛擬雙目] --> FS[FoundationStereo 深度]
  H --> RGBD[原生 RGB-D]
  H --> M[Grounding DINO 文字提示偵測]
  M --> I[SAM 2.1 逐框產生實例遮罩]
  FS --> FP[FoundationPose 已知盒／方塊網格]
  I --> FP
  FP --> G[GraspGen-X 實際 T701 夾爪條件]
  FS --> F[幾何過濾機器人、已知物件與固定盤]
  RGBD --> F
  W --> F
  FP --> F
  F --> N[nvblox CUDA TSDF / ESDF]
  N --> S[5 mm 原生 SDF＋量測表面保守外框]
  S --> C
  G --> V[取物與入盤兩端 SDK IK＋原始網格碰撞驗證]
  V --> C[原生 cuMotion 規劃]
  C --> P[PhysX 摩擦夾取、放置與鬆爪]
  P --> R[重新執行 Grounding DINO 和 SAM 2.1]
  RGBD --> R
  R --> FP
  R --> V
  P --> E[真值僅用於實際提起／盤內位置／干擾物位移驗證]
  W[左右腕 D405 類型 RGB-D] --> Video[Overview 主畫面＋三個相機小視窗]
  H --> Video
```

`scripts/run_multi_object_sorting.py` 為獨立執行器，沿用既有 Isaac Sim、SDK、FoundationStereo、FoundationPose、GraspGen-X 與 cuMotion 環境。`scripts/build_multi_runner.py` 由既有堆疊執行器擷取共同相機／影片／執行監控程式，產生這個獨立執行器；不要在執行中重新產生程式。

```powershell
python scripts/start_sdk_service.py --port 18712
$env:T701_HOST_PYTHON = (Get-Command python).Source
$env:PYTHONNOUSERSITE='1'
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s scripts/run_multi_object_sorting.py --headless --output outputs/multi-object-sorting/attempt-XX
Remove-Item Env:PYTHONNOUSERSITE
python scripts/evaluate_multi_perception.py outputs/multi-object-sorting/attempt-XX
python scripts/evaluate_multi_avoidance.py outputs/multi-object-sorting/attempt-XX
python scripts/polish_multi_sorting_video.py outputs/multi-object-sorting/attempt-XX
python scripts/package_multi_sorting_review.py
```

每輪使用新資料夾，保留失敗。`--capture-only` 僅檢查場景及分割，不代表完成抓取。`sorting_report.json`、模型輸出、候選分數、拒絕原因、cuMotion 原生規劃、相位影像、雙腕深度、指令軌跡與 MP4 是原始紀錄。`source_snapshot` 保存該輪執行來源，SHA 在報告內。模型輸入不包含 USD 物件真值。

[物件偵測與分割](t701-grounded-sam2.md)使用 Grounding DINO Base 和 SAM 2.1 Hiera Large。兩個模型只接收頭部 RGB 和提示。物件身分關聯才使用遮罩內的深度。初始 FoundationPose 與 GraspGen-X 使用 FoundationStereo 深度。盒子使用已知的 90 × 37.4 × 32 mm 幾何，方塊使用 35 mm 立方體。第 11 至 14 輪的歷史資料使用先前的自訂辨識方式。

`t701_pick/multi_grasp_selection.py` 保留正方體的座標軸排列，避免把局部 Y 軸朝上的估測強制改成局部 Z 軸朝上，進而旋轉夾爪的接近方向。候選必須在取物與盤內位置皆有 SDK IK 解，放置端也需通過原始三角網格檢查。這是從模型候選中篩選，沒有固定 TOOL_DOWN 抓取替代。

四個盤採固定場景校準位置，盤內槽位預留完整物件足跡與鬆爪空間；靜態加大盤沿原桌邊緣向外延伸。放置後使用重新拍攝的 RGB-D 與 FoundationPose 更新下一次規劃的障礙物位置。沒有物理焊接、吸附或抓取後瞬移。

目前餅乾盤為 175 × 241 mm，中心 X = 0.170 m、Y = ±0.373 m；三槽為 (0.145, ±0.3087)、(0.170, ±0.373)、(0.185, ±0.4433) m。最外槽兼顧前一盒的鬆爪距離與灰柱旁的完整腕部幾何。第三盒來源位置為 (0.350, ±0.295) m，第二組方塊為 (0.285, ±0.240) m，仍交錯排列。這些屬展示場景設計；正式控制仍需重新拍攝、推論與全路徑檢查。

`t701_pick/multi_task_plan.py` 先在模型觀測上預檢整輪十件，再還原共享的觀測姿態與初始關節／夾爪狀態，才允許物理取放。已通過的原生 cuMotion 路徑被快取；每次放置後，以新的 FoundationPose 支撐物姿態重新檢查下一件的完整原始 CAD 路徑。只有檢查衝突時才重新規劃同一模型抓取。報告分別保存 `whole_task_preflight_passed`、整輪計畫，以及各物件的 `plan_revalidation`，不能把虛擬預檢當成實際完成。

### 雙臂接近與搬運

`pick_approach`（空手接近）和 `sort_transfer`（夾物搬運）共用 [cuMotion 設定](../ros2_ws/src/t701_moveit_config/config/cumotion_optimizer.yaml)。左右臂都在第一次求解就使用原生關節限制、4 個初始解和 32 次 L-BFGS 初始迭代。第 11 輪使用完整 URDF 關節範圍。新版對每個活動關節分別計算本段的搜尋範圍。

```python
margin = 0.18  # rad, about 10.31 degrees
lower = np.maximum(urdf_lower, np.minimum(start, target) - margin)
upper = np.minimum(urdf_upper, np.maximum(start, target) + margin)
```

**餘量怎麼選？** `0.18 rad` 是人工選定、經第 12 輪完整模擬驗證的測試值。公式只計算各軸上下限。固定第 11 輪輸入、4 個初始解與 32 次初始迭代做[六組離線比較](results/comparison-11-12/search_sweep.csv)時，只限 J2 通過 17/20 段。七軸各留 0.18 rad 和 0.09 rad 都通過 20/20 段，TCP 總長分別為 5.471 m 和 5.105 m。0.09 rad 的離線路徑較短，尚未驗證完整物理取放。

例如第 11 輪接近第二盒 Oreo 時，左臂 J2 從 72.47° 到 34.34°。原機械極限約為 −16° 至 196°，依新公式可搜尋 24.02° 至 82.78°。這個限制適用於中途姿勢，起點和終點維持原值。待機臂另限制在原位 ±0.0001 rad 內。[DirectCuMotion](../t701_pick/direct_cumotion.py) 計算上下限，[原生求解器](../t701_pick/cumotion_core.py) 透過 [暫時的機器人模型](../t701_pick/cumotion_bounds.py) 套用限制，保留原始 URDF 與完整 CAD 碰撞檢查。下載[關節範圍互動圖](results/comparison-11-12/joint_limits.html)後可用瀏覽器切換物件、動作及關節。

若這兩個階段求解失敗，這條候選路徑會被拒絕。其他階段沿用原規則，含短距離 IK 插值、鬆爪退出與回待機位。其他階段的密集世界模型遇到原生求解失敗時，可在相同關節界限內用 16 個初始解與 64 次初始迭代重試。抓姿篩選也可嘗試平行夾爪的 180° 對稱姿態，每次均須通過起終點 IK 與整條路徑碰撞檢查。

**兩輪完整模擬**　第 11、12 輪均完成 10/10 件分類。20 段 TCP 規劃總長縮短 66.6%，模擬回授取樣總長縮短 58.9%。整輪影片時間僅減少 0.2 秒，平均落盤 XY 誤差由 1.671 mm 增至 1.756 mm。第 12 輪共 2,110 筆障礙物檢查通過，紅、藍方塊位移均為 0 mm。

[前後對照影片](media/t701-cumotion-comparison.mp4) · [整體數據](results/comparison-11-12/summary.csv) · [逐件比較](results/comparison-11-12/by_object.csv) · [逐段比較](results/comparison-11-12/by_phase.csv) · [負載與灰柱間距](results/comparison-11-12/payload_clearance.csv)

完成兩輪展示及上述影片與感知評估後，可執行下列命令，將路徑和實際關節指令配對。若使用其他輪次，替換相應的目錄名稱。

```powershell
python scripts/compare_multi_sorting.py outputs/multi-object-sorting/attempt-11 outputs/multi-object-sorting/attempt-12 outputs/multi-object-sorting/comparison-11-12
```

`summary.csv`、`by_object.csv`、`by_phase.csv` 和 `comparison.json` 分別保存整體、逐件、逐段與完整資料。距離只計入十次接近和十次搬運，實測採樣距離按兩輪相同的階段內時間點計算。放置、干擾物及灰柱檢查涵蓋整輪。兩輪各自重新拍攝，感知、抓姿和地圖可能略有差異。

`park` 採 `open_at_goal` 排程：前 80% 時間沿已驗證的關節路徑回待機位，夾爪保持釋放寬度；後 20% 在待機位固定關節、張開至 75 mm。總時間相應增加，手臂速度維持原設定。路徑與原地張爪都通過原始網格檢查，`dense_states()` 分別保留 3 mrad／2 mm 的取樣上限。這避免以固定夾爪寬度規劃後，執行時卻沿途張爪而碰到灰柱。

`scripts/run_nvblox_mapping.py` 在獨立 WSL Python 環境執行官方 `nvblox_torch 0.0.10.dev1+cu12ubuntu22`，不依賴 ROS。輸入為頭部 FoundationStereo／原生 RGB-D，以及左右腕部原生深度；共三個光學視角、四種深度來源，每種重複積分四次，不能視為十六個獨立觀測。機器人以量測關節和 URDF CAD 過濾；可動物以 FoundationPose 外框過濾；固定盤以校準位置過濾，再保留精確解析幾何供規劃。

過濾是自訂 Python 前處理：深度反投影後，將落在機器人（每側外加 6 mm）、FoundationPose 物件（8 mm）與校準盤（8 mm）內的像素深度設為 0，再呼叫 `mapper.add_depth_frame()`。校準盤早期只加 2 mm，後來增至 8 mm，以減少深度邊界／盤緣附近體素保守膨脹對精密放置的干擾。原始 RGB-D 未被覆寫，另存各相機 filtered depth 與 map mask。這是建圖前的排除，不是已融合可動物的動態刪除。

兩根灰色障礙柱的 USD 位置只提供場景生成與事後驗證。控制使用實際相機量測經 nvblox 產生的 TSDF 表面、ESDF 與保守表面外框。TSDF 截斷距離為 16 個體素；ESDF 網格大小為 89 × 213 × 84、體素邊長 5 mm。`t701_pick/native_esdf.py` 把公尺單位的 signed distance 直接載入原生 `cumotion.Obstacle.Type.SDF`，並保留網格原點、方向、觀測遮罩及 SHA。原生 SDK 額外扣除半個體素對角線（4.330 mm）。未觀測格設為 +1 m；本展示只驗證已觀測的靜態障礙物，不涵蓋未知空間安全或動態障礙。

cuMotion 世界碰撞模型另外包含完整夾爪 CAD 表面的保守球覆蓋（3 mm 體素、每指 2,169 顆球）。原有較稀疏的模型在小障礙柱附近可能漏掉指尖；最後仍以獨立 SDK 原始三角網格檢查所有路徑。攜帶物在自由搬運階段另以工具座標 50 × 45 × 94 mm 包絡參與原生世界避障；接近支撐面時則保留精確攜帶物幾何檢查。這是規劃用虛擬附載，沒有物理焊接。完整十段取放軌跡需先通過檢查才能執行；關節取樣間隔不超過 3 mrad，夾爪變化不超過 2 mm。執行另以量測關節紀錄檢查，事後用 USD 障礙柱與實際攜帶物姿態驗證，避免把規劃成功誤當物理成功。

`world_wrists=True` 額外採用腕部 CAD 表面的 5 mm 保守球覆蓋：左 3,963、右 3,972 顆。preflight-09 的未執行退出路段被原始網格拒絕；`scripts/audit_native_wrist.py` 在同一關節狀態證實舊的右腕 24 球模型回報 +44.047 mm，補齊後為 −5.655 mm，能讓原生規劃器先看見該處碰撞。每輪來源存檔與 `world_wrist_geometry_sha256` 可區分有無啟用新版模型；不能把較早影片宣稱為已驗證新版。

`scripts/export_nvblox_pointcloud.py` 輸出離線可旋轉的 Plotly HTML，以及 RGB-D 外觀點雲、TSDF 障礙物表面、含 `signed_distance_m` 欄位的 ESDF 彩色距離點雲 PLY。ESDF 點雲取樣的是空間距離場；視覺化表面需取接近零距離的格點或 TSDF 表面。cuMotion 直接查詢距離網格，不需要先轉成點雲。右圖亮綠色點是 TSDF 表面，半透明彩色點是周圍的 ESDF 距離場。

右側比較圖另有繪圖 ROI，只展示灰柱附近；不能把它當成完整 ESDF。互動 HTML 提供工作區抽樣切換（已觀測、−25 至 +150 mm，最多 40,000 點），並另存 `esdf_workspace_cloud.ply`。TCP 距離數據來自距離網格插值抽樣，並非完整機器人或攜帶物的最小淨空；實際安全判定仍使用原生世界碰撞模型與獨立 CAD 路徑檢查。

影片以 overview 為主，頭部與雙腕為輔助小視窗；初始深度階段暫時放大頭部畫面並顯示深度有效率及與原生 RGB-D 的差異。6DoF 框與抓取候選只疊在對應的靜止觀測階段，未假裝連續追蹤移動物體。模型推論時模擬暫停，因此影片表示模擬時間，不能解讀成即時推論速度。所有相機為理想虛擬 D435i/D405 類型，未宣稱硬體實機校正。

最終結果以 `outputs/multi-object-sorting/review/results.md` 與 `validation.csv/json` 為準；設定與規劃成功不等於物理分類成功。

已驗證的 attempt-11 完成實際物理模擬分類 10/10，紅／藍方塊位移各 0 mm；2,112 筆量測運動狀態與實際攜帶物姿態的事後障礙物檢查通過。盤內 XY 誤差平均 1.671 mm、最大 2.292 mm。初始 12 物件 FoundationPose 位置誤差平均 1.009 mm、最大 4.478 mm；幾何對稱性修正方向誤差平均 0.751°。760 次原生規劃呼叫完成，實際執行的 10 件皆以新觀測通過快取路徑再驗證，無需重新規劃。

第 11 輪本機完整 MP4 為 1920 × 1080、15 fps、5 分 15.933 秒，共 4,739 幀。放大版僅裁切 overview，保留全部幀數與時間順序，本儲存庫收錄其中的 [60 秒精華](media/t701-sorting.mp4)。[第 11 輪逐件資料](results/attempt-11/final_validation.csv)收錄該輪 10 件數據。`review/validation.csv` 與 `attempts.csv` 保留所有開發輪次。四條未執行的直線關節搬運參考會與 nvblox 障礙物外框相交；實際採用的是通過檢查的 cuMotion 路徑，見 `attempt-11/avoidance_comparison.csv`。

開發紀錄：attempt-06 實際完成前四件分類，第五件在執行前因攜帶物與 nvblox 外框碰撞而停止。preflight-08 加入攜帶物後通過該搬運路段，但夾爪鬆開退出時，保守球模型與前一盒仍有 1.534 mm 重疊。後續版本將餅乾槽位間距沿 Y 增加 8 mm，並將盤長由 225 增至 233 mm。這些是不同版本的開發試驗，不能合併宣稱為固定設定的成功率。
