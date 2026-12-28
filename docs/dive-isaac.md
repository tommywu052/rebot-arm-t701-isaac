# QwenDive、LV-Skydive 與 T701 雙臂取放驗證

先看 [本次雲端試跑紀錄](results/dive-isaac/validation.json)。兩個前端都取得對應的任務編號。這次的 Windows、WSL2、GPU 與 Isaac 資源檢查未通過，兩輪均為 `BLOCKED`，實際進入模擬的輪數為 0。實際抓取、碰撞、落盤與影片仍待 GPU 主機驗證。

## 在既有的 Windows Isaac 主機上執行

在原本能跑[雙盒視覺取放](t701-vision-sorting.md)的專案目錄開 PowerShell。沿用本機的 `external`、`outputs`、產生的 T701 URDF 和 WSL2 模型。新電腦先依[環境建置](setup.md)準備 Windows Python 3.12、Git、FFmpeg、NVIDIA 驅動、Isaac Sim 6.0.1、cuMotion 1.1.0、Ubuntu-22.04 離線 SDK 與視覺環境。自動測試 LV 還需要具備原生 WebSocket 的 Node.js，建議 22.15 以上。

```powershell
git fetch origin
git switch feat/dive-isaac-dual-pick-place
python scripts/verify_dive_isaac.py --gui
```

第三行會依序測 QwenDive 與 LV-Skydive。省略 `--gui` 可在背景渲染。預設使用 `C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64`，可加 `--isaac-root "D:/Nvidia/isaac-sim"`。每輪預設上限 3600 秒，可加 `--timeout 5400`。驗證程式在執行期間佔用本機 18771 埠，結束後釋放。WSL 離線 SDK 沿用專案的 18712 埠與常駐方式，可用 `--sdk-port` 覆寫。

啟動器檢查 NumPy、Pillow 與 websockets。若當前 Python 缺少套件，它會建立 `outputs/envs/dive` 並安裝相依套件，不修改 Kit。第一次會將 [QwenDive](https://github.com/SSS-Sunshine/QwenDive/tree/6981c913dace576e3982d4cc9ab7d35b7a6b273d) 與 [LV-Skydive](https://github.com/weiguangzhao/LV-Skydive/tree/7765bfe7f2efd0e4a964f48d7097c3e3a5b27c84) 下載至 `external`。若已備妥原始碼，可指定 `--qw-root`、`--lv-root`。實際使用的 13 個檔案依 [clients.json](../t701_dive/clients.json) 核對雜湊，既有目錄不會被重設或覆寫。啟動器不下載 Isaac Sim、SDK 或 AI 模型權重。

## 兩個前端共用的任務

```mermaid
flowchart TD
  Q["QwenDive 本機快捷指令"] -->|/api| S["T701 任務服務"]
  L["LV-Skydive 按鈕"] -->|/control| S
  S --> J["單一任務與獨立目錄"]
  J --> I["Isaac Sim 雙盒場景"]
  I --> F["FoundationStereo 與分割"]
  F --> P["FoundationPose 轉到 base_link"]
  P --> G["GraspGen-X 與 SDK IK"]
  G --> C["統一介面 plan_cumotion"]
  C --> M["原生 cuMotion 與網格檢查"]
  M --> E["PhysX 雙臂執行"]
  E --> V["腕部、抬升與落盤判定"]
  E -->|關節與 RGB| S
  V -->|本輪結果| S
```

自動驗證會複製必要的 QwenDive 程式到暫存目錄、套用 [qwendive.patch](../t701_dive/qwendive.patch)，再將「T701 雙臂取放」交給原本的 `try_execute_local_shortcut`。LV 測試使用 Node 以最小的 DOM 替身掛載同一個按鈕，執行 onclick 與上游 `stationSocket`。兩者都連到本機服務，必須取得各自的任務編號。這個模式不測語音、LLM 意圖辨識、完整桌面或瀏覽器繪製。

每個前端獨立啟動一輪 [run_snack_sorting.py](../scripts/run_snack_sorting.py)，各輪內雙臂同步。沿用 [v3 的 trial-16](../config/snack_validation_cases_v3.json)，種子為 20261213，Oreo 旋轉 20°，洋芋片盒旋轉 15°。左臂將 Oreo 放黃盤，右臂將洋芋片盒放綠盤。每輪重新取像、推論和規劃。物件真值只用於評估，沒有使用舊結果代替本輪輸出。

| 模組 | 責任 |
| --- | --- |
| [station.py](../t701_dive/station.py)、[jobs.py](../t701_dive/jobs.py) | 本機 WebSocket、任務互斥、拒絕過期指令、取消、逾時與結果回報 |
| [model.py](../t701_dive/model.py)、[providers.py](../t701_dive/providers.py) | 統一狀態、場景、軌跡、關節座標與單位，保留 VLA 和 RL 提案介面 |
| [isaac_task.py](../t701_dive/isaac_task.py) | 檢查雙臂與夾爪順序，轉換 FP 位姿，將多點 IK、抓持物和障礙物交給共同的 cuMotion 介面，逐步驗證命令並回傳狀態 |
| [validation.py](../t701_dive/validation.py) | 核對回合、相機外參、原生求解日誌、軌跡、執行期網格檢查與兩盒實際位置 |

統一狀態採 [Seeed SDK 16a9ae4](https://github.com/Seeed-Projects/reBot-Arm-T701-SDK/tree/16a9ae4a22df31aa66d6d4ca4f61279c1790728f) 的關節定義。Isaac 端保留專案原先固定的 [0f6c6ed](https://github.com/Seeed-Projects/reBot-Arm-T701-SDK/tree/0f6c6ed090e2ebfa4c8dbd51dbf4ab2493cc0c51) URDF、離線 IK 和碰撞模型。兩個模型轉換時右臂 J1、J4、J7 改變正負號。角度為 rad，角速度為 rad/s，開口為兩指間距 m。實際執行限於 Isaac，未載入馬達驅動、VLA 或 RL 權重。沒有指定 `--dive-source` 時沿用原始腳本流程。

## 如何判讀

終端機第一行顯示 `outputs/dive/<suite>`。檢查該目錄的 `validation.json` 與兩組 `<job_id>` 子目錄。任務編號相符只表示接單成功。

| 結果 | 判讀 |
| --- | --- |
| `PASSED`，結束碼 0 | 兩個前端各自完成一輪，且兩盒都通過下列驗收 |
| `BLOCKED`，結束碼 2 | 兩輪在啟動前都缺少必要資源，逐輪查看 `missing` |
| `FAILED`，結束碼 1 | 有一輪失敗、被取消或結果不完整，先查看 `job.json` 和該階段日誌 |
| `INCOMPLETE` | 整組測試尚未完成，不能計入成功 |

1. 每輪獨立核對 FP 兩個 6DoF 位姿和拍攝當下的外參，並確認左右臂分配。
2. 接近、下降、夾緊、抬升、搬運、降低、釋放、退回都必須出現。核對 `direct_plans.json` 與 `cumotion_native_calls.jsonl` 的階段、結果和關節範圍檢查，保留原先的端點、路徑和執行期網格檢查。僅夾爪動作的階段允許沒有新的原生關節求解。
3. 兩腕各有至少 25 個目標支援點。兩盒中心都須抬至 Z 大於 176 mm。穩定後盒身完整在指定盤內，中心 XY 誤差小於 35 mm，Z 誤差小於 12 mm。
4. 檢查 `observations.jsonl`、`joint_targets.npz`、`sorting_report.json` 和 `t701_snack_sorting.mp4`。只看到 Isaac 程序正常結束不會判定成功。

## 手動查看與取消

另開一輪服務時執行 `python scripts/verify_dive_isaac.py --serve --gui`，開啟 [LV 控制台](http://127.0.0.1:18771/)。可點「雙臂取放」或「取消模擬」。服務僅綁定本機。關閉分頁不會取消已提交的任務。服務先送出取消標記，若執行中的子程序超過 10 秒仍未結束，會嘗試終止該程序樹。此操作不會制動實體機械臂。

完整 QwenDive 桌面測試需另備與清單相符的工作副本，在該副本套用補丁，讓 QwenDive Python 環境可匯入本專案的 `t701_dive`、NumPy 和 websockets。不要修改自動驗證使用的原始碼目錄。可用「T701 雙臂取放」、「T701 任務進度」、「T701 物件定位」、「T701 停止」。定位查詢回傳本輪規劃時的快照。若需直接接入工具，送 JSON 到 `ws://127.0.0.1:18771/api`，只接受單欄位 `{"op":"pick_place"}` 或 `job`、`state`、`scene`、`capabilities`、`stop`。

## CPU 回歸測試

安裝專案 `requirements.txt`、Pillow 和 `websockets>=14.2,<17` 後執行下列指令。測試使用原專案的雙盒路徑建構器，將 IK、原生規劃與碰撞服務換成測試替身，另用合成資料測試驗收失敗情況。這些測試不計入物理成功率。

```powershell
python -m unittest discover -s tests -p "test_dive_isaac.py" -v
```
