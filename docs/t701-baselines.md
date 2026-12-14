# T701 方塊抓放基準與延伸實驗

此頁記錄早期基準。最新的[三相機多物件分類與避障](../README.md)採用獨立的執行入口。

Oreo／洋芋片盒的新三相機 FoundationStereo＋FoundationPose＋GraspGen-X＋cuMotion 流程，請見 [T701 視覺分類放盤](t701-vision-sorting.md)。以下原有方塊基準仍採固定工具朝向。

使用 Seeed T701 的雙臂／活動夾爪 URDF 與 STL，在 **Isaac Sim 6.0.1** 建立桌面夾取原型。
第一版由頭部相機的 RGB 與深度偵測一顆 **35 mm 紅色方塊**，右臂完成接近、下降、閉爪、提起、移動、放開與退回。
左臂保持初始位置。Windows 執行相機與 PhysX 模擬，WSL2 執行 T701 SDK 的原始 FK／IK 方法；不初始化馬達或連接硬體。

## 執行

本機 Isaac Sim：`C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64`。
在這個專案目錄執行 PowerShell：

```powershell
python scripts/fetch_assets.py
python scripts/prepare_urdf.py
# 首次安裝：WSL2 Ubuntu-22.04，建立獨立 Python 3.10 venv
$projectWsl = wsl -d Ubuntu-22.04 -- wslpath -u (Get-Location).Path
wsl -d Ubuntu-22.04 -- bash "$projectWsl/scripts/setup_wsl_sdk.sh"
# 啟動或重用 WSL FK／IK 服務（背景、無額外視窗）
python scripts/start_sdk_service.py
# 開啟視窗，執行後保留場景
./scripts/run_sim.ps1 -KeepOpen
# 或無視窗執行完整驗證
./scripts/run_sim.ps1 -Headless
# 僅驗證相機與物件定位
./scripts/run_sim.ps1 -Headless -PerceptionOnly
# 錄製全景＋頭部相機並排 MP4（需 PATH 中有 FFmpeg）
./scripts/run_sim.ps1 -Headless -RecordVideo
# 五個隨機起點，各回合重新啟動模擬、由相機重新定位，合併所有回合影片
python scripts/run_random_trials.py --output outputs/random-sdk-601
# 雙臂：每回合兩個不同隨機位置的方塊，預設三回合並錄製全部影片
python scripts/run_dual_trials.py
```

其他安裝位置：

```powershell
./scripts/run_sim.ps1 -IsaacRoot 'D:/isaac-sim-6.0.1' -Headless
```

啟動器使用 Isaac 隨附 Python，停用 Windows 使用者 site-packages，避免外部 NumPy 汙染。
不需要在系統 Python 安裝 Isaac Sim。第一次匯入會產生 USD，之後依 URDF 與匯入設定雜湊使用快取。
`run_sim.ps1` 會先啟動／檢查 SDK 服務；直接呼叫 `run_isaac.py` 或 `run_random_trials.py` 前請先執行 `start_sdk_service.py`。
服務不可用時會失敗，不會退回 SciPy IK。

離線測試只需系統 Python 的 NumPy、SciPy、pytest：

```powershell
python -m pytest -q tests
# 真正跨 Windows／WSL 的整合測試
$env:T701_TEST_SDK = '1'
python -m pytest -q tests
Remove-Item Env:T701_TEST_SDK
# 左右臂 FK 與完整五條路徑（965 次 IK）的驗證
python scripts/verify_sdk_service.py
```

## 流程與座標

1. `fetch_assets.py` 下載 SDK 快照並核對 SHA256，原始碼保留在 `external/`。
2. `prepare_urdf.py` 產生 `outputs/assets/T701_sim.urdf`：改成絕對網格路徑、補上手指 effort/velocity、將手臂速度限制為 1 rad/s。上游檔案不變。
3. Isaac 6.0.1 的 `URDFImporter` 轉成固定基座 USD；使用凸分解碰撞幾何。
4. `RtxCamera` + `CameraSensor` 產生同解析度 RGB 與 **distance_to_image_plane**。
5. 紅色連通區＋有效深度反投影，利用桌高與已知方塊尺寸取得中心位置。
6. 每個笛卡爾路徑點送至 WSL SDK 求 IK、檢查關節限制與解的連續性，再下發 PhysX 關節位置目標。
7. 用實際物件高度檢查提起，用最終位置檢查放置。沒有物件瞬移、吸附或固定到手指的作弊邏輯。

所有距離為公尺、角度為弧度。世界／機器人基座座標：Z 向上；相機 optical 座標：X 向右、Y 向下、Z 向前。
使用 `p_world = T_world_optical @ p_optical`。
USD Camera 採 X 向右、Y 向上、−Z 看前方，因此以 `R_world_optical @ diag(1,-1,-1)` 轉換。
深度為光軸 Z 距離，不是相機到像素表面的射線長度。

相機位置暫設在基座 `[0.07, 0, 0.78]`，朝向桌面。這是模擬頭部視角，**尚未套用實機 D435 的安裝外參、失真或深度雜訊**。
工具 TCP 暫設在 joint7 的 `[0.180, 0, 0]`，由指尖網格估計，需實機標定。
夾爪 action 是兩指內側總開口（公尺），映射為模擬滑動關節 `[gap/2, -gap/2]`，不是實機夾爪馬達角度。

### 隨機位置實驗

`run_random_trials.py` 預先用 seed `20261206` 產生五個起點，X 在 `[0.25, 0.37]`、Y 在 `[-0.28, -0.20]` 公尺，
起點彼此至少相距 35 mm。取樣不根據 IK、視覺或抓取成功與否篩選；所有回合都嘗試並記錄。
這是右臂桌面區域內的測試，不代表整張桌面或整個機器人工作空間。
隨機位置只用來建置場景，規劃器只接收頭部 RGB-D 的偵測結果；物件真值只用於誤差與結果評估。
每回合將物件提起 100 mm，放到同一個綠色目標區。

SDK 結果在 `outputs/random-sdk-601/`：`summary.json` 包含預先取樣的所有位置、逐回合成功與失敗、定位誤差、SDK 方法來源與 RPC 次數；
`trial-01/` 等子目錄各保留原始影像、觀測、log、報告與影片；`t701_random_pick_place.mp4` 串接錄到的所有回合。
影片逐回合顯示 Trial 編號與相機估計的初始座標。失敗回合不會從摘要刪除。

```powershell
python scripts/run_random_trials.py --seed 20261206 --trials 5 --output outputs/random-sdk-601
```

### IK backend

目前預設且唯一的模擬解算路徑是 **Windows `SDKArmClient` → localhost:18701 → WSL2 T701 SDK**。
服務在 Ubuntu-22.04 的 `~/.venvs/t701-sdk-py310`，使用 Python 3.10、廠商 Linux x86_64 wheel、Pinocchio 與 OSQP。
廠商 wheel 檔名為 `hightorque_robot-1.2.0-cp310-cp310-linux_x86_64.whl`，內部 distribution metadata 版本標為 `1.0.0`；服務如實回報版本，沒有重包或修改它。

`sdk_offline.py` 直接將 `Lib.t701_ht.T701HT` 的原始 function objects 綁定至離線設定物件：
重用 SDK 的模型載入、FK、Jacobian、DLS IK 方法，不建構會連接馬達的 `T701HT()`。
原始 SDK 檔案不變，也沒有替換／模擬原生馬達模組。
優先使用 SDK `inverse_kinematics(..., multi_init=False, eps=1e-5)`；若 DLS 迭代會越過限位，才使用 SDK `Lib.qp_ik.PinocchioOSQPIK`。
每次回覆會標示使用 SDK DLS 或 SDK QP；**沒有本地 SciPy IK fallback**。

傳輸座標為 URDF model radians。服務依 YAML `joint_signs` 轉成 SDK motor radians，並將 TCP 目標轉成 joint7 目標：
`p_joint7 = p_TCP - R_TCP @ [0.180, 0, 0]`。回傳前以 SDK FK 驗證殘差，再把角度轉回 model radians。
最初 ready pose 使用既有模擬儲存的關節姿態作為 seed，其餘路徑使用上一個 SDK 解作為 seed。
舊 SciPy IK 程式已移除，`kinematics.py` 只保留作測試用的獨立 FK 參考；模擬不匯入它。

`outputs/wsl-sdk/requirements.lock.txt` 是實際安裝套件清單，`verification.json` 保存 FK 比對、路徑與 RPC 驗證結果。
舊 SciPy 五回合結果留在 `outputs/random-601/`，方便對照。

## 程式位置

| 檔案 | 用途 |
|---|---|
| `scripts/run_isaac.py` | 6.0.1 場景、感測器、PhysX 控制、執行與評估 |
| `t701_pick/perception.py` | RGB-D 物件定位，沒有使用物件真值或 segmentation ID |
| `t701_pick/sdk_client.py` | Windows 常駐 TCP client，FK／IK 全部呼叫 WSL |
| `t701_pick/sdk_offline.py` | 原始 T701 SDK 運動學方法的離線轉接 |
| `scripts/serve_sdk.py` | WSL FK／IK 服務，僅綁定 loopback，不提供馬達操作 |
| `scripts/start_sdk_service.py` | Windows 啟動／檢查 WSL 服務 |
| `scripts/run_dual_isaac.py` | 雙臂同步抓放、開啟 PhysX 自碰撞、執行中避碰 |
| `scripts/run_dual_trials.py` | 多組隨機雙方塊測試與影片合併 |
| `t701_pick/dual_plan.py` | 左右臂 SDK 路徑、完整預檢與同步／錯開排程 |
| `t701_pick/collision.py` | WSL 的 Coal 凸包距離查詢，含手指與負載 |
| `t701_pick/geometry.py` | 相機 optical／world 座標，不包含 IK |
| `t701_pick/appearance.py` | 依實體參考圖分配白／綠／黑／金屬材質，僅變更可視表面 |
| `t701_pick/kinematics.py` | 僅供獨立 FK 交叉驗證，已移除舊 IK |
| `t701_pick/task.py` | 抓放步驟、右臂工作區與工具朝向 |
| `t701_pick/coordinates.py` | 後續 SDK 介接用的 model／motor 正負號轉換 |

目前的桌高、物件起點、放置區、相機位置在 `run_isaac.py`；工作區限制在 `task.py`。
改變佈局後應重新驗證 IK 與碰撞，並保持方塊在影像內。物件真值只用於評估定位誤差與抓放結果。

### 實體參考配色

USD 已依提供的三張白綠配色參考圖調整：白色機身與手臂、綠色臉框／肩部環／腕部飾帶／夾爪外殼，
黑色眼睛／胸口開口／腕部感測器支架／夾爪指尖，以及銀灰色導軌與金屬件。
每個 STL 的可視網格使用材質子集合，肩環以解析圓環貼圖避免三角面邊界鋸齒。
參考色由圖面估計，尚未取得廠商正式色號。

```powershell
python scripts/build_appearance.py
# 以 Isaac Sim 6.0.1 產生正面與兩側預覽，不連接硬體
$env:PYTHONNOUSERSITE = '1'
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s scripts/render_appearance.py
```

雙臂資產入口：`outputs/assets/T701_reference_colors.usda`；單臂控制範例使用的資產入口：
`outputs/assets/T701_reference_colors_single.usda`。兩者都仍是完整的雙臂模型，只是源自不同的物理設定快取。
入口引用旁邊的 appearance 與原 USD payload 目錄，移動時需一併保留相依檔案。
單臂／雙臂執行腳本會自動載入新配色；配色變更不涉及碰撞網格、質量、關節、慣量或控制參數。
預覽在 `outputs/appearance/`，`validation.json` 記錄幾何與物理屬性的比對結果。

## 執行產物

單回合預設寫入 `outputs/run-sdk/`，會更新同名結果：

- `report.json`：running／passed／failed、定位誤差、提起與放置結果、SDK 方法來源、來源 SHA256 與 FK／IK RPC 次數。
- `events.jsonl`：各階段物件位置與 TCP 追蹤誤差。
- `head_*.png`、`overview_*.png`：相機實際渲染影像。
- `observation.npz`：RGB、深度、內參、外參。
- `joint_targets.npz`：帶模擬時間的關節目標與實際 DOF 名稱順序；完整動作完成後寫入。它不是完整訓練資料集。
- `scene.usda`：場景組態，可在 Isaac 開啟；不是時序回放，動態狀態以影像／執行紀錄為準。
- `t701_pick_place.mp4`：使用 `-RecordVideo` 時產生的 30 fps 並排影片，附模擬時間與階段名稱。

保留不同試驗可直接使用原生入口的 `--output`：

```powershell
$env:PYTHONNOUSERSITE = '1'
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s scripts/run_isaac.py --headless --output outputs/trial-02
```

## 目前範圍

- 辨識的是受控環境中的紅色方塊，已知尺寸、桌高、近似水平頂面；不包含任意物件語意辨識或 6D pose estimation。
- 相機為理想 RGB-D；摩擦、質量與控制增益為模擬初值，未做 sim-to-real 辨識。
- 單臂舊範例未開啟自碰撞。新的雙臂範例開啟自碰撞並加入下述路徑檢查與排程；仍不代表能處理任意障礙配置。
- 抓取檢查以提起物件與放置結果為準，尚未整合接觸力監測或滑落恢復。
- 不需先訓練 AI；這個基準通過後再加入多物件偵測、抓取候選、碰撞規劃與學習資料錄製。

## 雙臂、雙方塊與避碰

Windows 執行：

```powershell
python scripts/start_sdk_service.py
python scripts/run_dual_trials.py --trials 3 --seed 20261208
```

每回合由同一張頭部 RGB-D 影像定位 **藍色方塊（左手）** 與 **紅色方塊（右手）**。
兩個起點各自隨機取樣：X 為 0.26–0.35 m，左右 Y 分別為 0.21–0.28 m、−0.28 至 −0.21 m。
放置位置固定為左側黃色區 `[.30, .34, .1175]`、右側綠色區 `[.30, -.34, .1175]`。
取樣位置只用於生成場景；運動規劃使用相機估計值。

1. 由 WSL SDK 為兩臂求解接近、下降、夾緊、提起、移動、下降、放開與退回的位姿路徑。
2. WSL 的 Pinocchio／Coal 讀取含 4 個手指滑動關節的完整 URDF，共 19 個 link。
   每個 STL 產生一個包含原網格的保守凸包。直接三角網格距離查詢太慢，因此不在控制流程使用。
3. 對完整雙臂狀態、軀幹、桌面與兩個物件檢查 4 mm 規劃裕度。物件每側加 15 mm 位置誤差包絡；
   只有被分配手臂的兩個手指 link 允許與自己的方塊接觸。攜帶物件的中心由 SDK FK 跟隨夾爪估計。
4. 線性關節插值每步最大 0.003 rad；夾爪開口也隨步插值。同步路徑若不通過，檢查兩種錯開執行順序；
   所有候選都不通過就拒絕執行，不會跳過 guard。
5. 執行時約每 0.033 s 使用實際關節回授與 +0.10 s 的命令預測再檢查，保留 2 mm 停止閾值。
   此外 Isaac 的自碰撞與凸分解接觸模型均啟用。

碰撞矩陣排除直接相連的 link，以及每側一組 `joint5_link`／`joint7_link` 的 CAD 固有腕部重疊。
**所有左右臂交叉配對都保留**，不以「不同工作區」取代碰撞檢查。實際排除清單寫入 SDK metadata 與報告。
目前是離散取樣的保守路徑檢查與停止機制，沒有連續碰撞保證，也不是實機安全認證。
放置時方塊與桌面的接觸是預期接觸，桌面檢查針對機器人 link；物件間仍檢查距離。

預設產物為 `outputs/dual-random-sdk-601/summary.json` 與 `t701_dual_random_pick_place.mp4`。
逐回合保留 `preflight.json`、實測／預測檢查次數、最小裕度、SDK RPC 統計、觀測、影像與關節目標。
影片顯示兩個相機視角、每回合編號、視覺估計位置與 guard 最小裕度。
跨 WSL 測試包含安全姿態、互相穿入的雙臂姿態、桌面阻擋，以及兩色物件辨識。

## 後續接實際頭部相機與馬達控制

維持 `perception.py` 與任務層，替換以下邊界：

1. **相機輸入**：用 RealSense 取得時間對齊且 depth 已對齊 color 的 RGB-D。依裝置 depth scale 轉成公尺，使用該解析度的校正內參。
2. **外參**：做固定相機 eye-to-hand 標定，量得 `T_base_optical`；另標定桌面高度與 TCP。不能直接沿用這份模擬外參。
3. **機器人 backend**：使用 SDK 的回授與動作介面；先將 model 關節角經 `joint_signs` 轉成 motor 角，再校驗實機限制。
4. **夾爪**：實測馬達角度與開口寬度關係、夾持力矩上限；不能把模擬的滑動關節數值直接傳給馬達。
5. **部署前補齊**：全路徑碰撞檢查、軟體逾時、硬體停止流程、相機與實機回授同步，再低速驗證固定物件。

現有 WSL 服務提供 FK／IK 與碰撞查詢，不會對實機下指令。實機部署仍需另外實作回授、控制頻率與停止流程，並驗證 USB／CAN 連線。

## 來源

- T701 資產與 SDK：https://github.com/Seeed-Projects/reBot-Arm-T701-SDK （MIT；保留來源 LICENSE）
- 硬體設計與 BOM：https://github.com/Seeed-Projects/reBot-Arm-T701 （硬體另依 CERN-OHL-W-2.0）
- Isaac API 以本機 6.0.1 隨附的 URDF import、experimental core 與 RTX camera 範例為依據。

上游 SDK 固定在 commit `0f6c6ed090e2ebfa4c8dbd51dbf4ab2493cc0c51`。
`external/source.json` 記錄來源 commit 與封存檔 SHA256；下載後與既有解壓內容均會校驗，避免不知情地使用不同版本資產。

## MoveIt 2 / OMPL skill

The callable dual-arm manipulation workspace is documented in
[ros2_ws/README.md](../ros2_ws/README.md). It retains the white/lime Isaac Sim
6.0.1 USD, WSL SDK FK/IK and dual-arm collision guard, with native MoveIt OMPL
planning and a native cuMotion standalone GPU adapter. The ROS skill interface
is shared by both planners; see the workspace guide for installation and benchmarks.


## GR00T N1.7 模擬實驗

Windows 上的 Isaac Sim 6.0.1 使用 T701 雙臂與既有原生 cuMotion 規劃器。每回合獨立抽樣左右方塊的桌面座標，藍方塊放到黃區，紅方塊放到綠區。訓練採用 100 個成功的完整抓放回合；失敗種子與錯誤保留在採集報告。頭部 RGB、兩臂各七軸實測角度、兩個實測夾爪開口與下一步位置命令，以模擬時間 15 Hz 同步記錄。角度使用 URDF model radians，夾爪使用公尺。

```powershell
./scripts/run_gr00t_sim.ps1 -Mode Collect
./scripts/run_gr00t_sim.ps1 -Mode Expert
```

採集可用同一輸出路徑續跑，並在完成 100 回合後自動驗證影像長度、關節順序與數值，再匯出 GR00T LeRobot v2.1。跨主機資料可用匯出程式的 `--additional-collection` 合併，種子必須互不重疊。Windows 系統 Python 需有 NumPy、PyArrow，PATH 需有 FFmpeg 和 FFprobe。預設資料根目錄為 `H:/nvidia/t701-gr00t`，即 WSL 內的 `/mnt/h/nvidia/t701-gr00t`。逐回合成功標記寫入 `collect/seed-*/result.json`，進度在 `collect/collection.json`。

WSL2 的微調入口使用 NVIDIA Isaac-GR00T 原始碼 `83485ee431d67abd90f3d7032e917df368bef05f`，依上游說明用 Python 3.12 與 `uv sync --locked` 建立環境。模型需要 Hugging Face 帳號取得 Cosmos-Reason2-2B 存取權，並讓 WSL 的 Hugging Face client 讀到該帳號憑證。[NVIDIA GR00T 微調文件](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/getting_started/finetune_new_embodiment.md) · [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B)

從專案目錄在 WSL 執行下列指令。微調使用 `NEW_EMBODIMENT` 和單卡 2,000 steps，採用 Adafactor 並以 4 筆 microbatch 累積 8 次梯度，等效 batch size 為 32。模型 checkpoint 完成後啟動 loopback 推論服務。

```bash
bash scripts/finetune_gr00t.sh /mnt/h/nvidia/t701-gr00t/lerobot-t701 ~/t701-gr00t/checkpoints
~/t701-gr00t/upstream/.venv/bin/python scripts/serve_gr00t_policy.py ~/t701-gr00t/checkpoints/checkpoint-2000
```

```powershell
./scripts/run_gr00t_sim.ps1 -Mode Policy
```

`Expert` 與 `Policy` 預設評估相同的 20 個留出種子，自 20361208 起。模型根據頭部 RGB、實測關節與英文任務指令預測 16 步動作，每執行 4 步即取得新觀測。cuMotion 用於專家對照，模型 rollout 由預測的關節和夾爪命令驅動。PhysX 中的方塊高度與最終位置用來評估雙臂是否都成功提起並放到指定區。兩種模式都記錄逐回合結果、落點誤差及頭部影像，結果分別在 `expert/collection.json` 和 `policy/collection.json`。


GR00T 模擬推論可用 `-PolicyCollisionGuard observe` 保留 2 mm 幾何警示並繼續該回合。執行紀錄會標記第一次警示來自實測姿態或預測目標。預設 `enforce` 會中止觸發警示的回合，並保存停止前的頭部影片。兩種模式皆使用 PhysX 接觸和關節限位。
