# 從頭部 RGB 到 T701 抓取

本機沿用 [NVIDIA Isaac ROS 4.6 多物件取放](https://nvidia-isaac-ros.github.io/v/release-4.6/concepts/manipulation/pick_and_place.html)的偵測、分割及姿態估測分工。模型以獨立 WSL Python 程序執行，無須 ROS 2。使用 [Grounding DINO Base](https://huggingface.co/IDEA-Research/grounding-dino-base) 及 [SAM 2.1 Hiera Large](https://huggingface.co/facebook/sam2.1-hiera-large) 的 PyTorch 權重，沒有部署 Isaac ROS 節點或 TensorRT 引擎。

```mermaid
flowchart LR
  H[頭部 RGB] --> D[Grounding DINO]
  P[文字提示] --> D
  D -->|偵測框| S[SAM 2.1]
  D -->|類別與分數| T[同類實例關聯]
  H --> S
  H --> F[FoundationPose]
  S -->|實例遮罩| F
  K[相機內外參與已登錄尺寸] --> F
  Z[已對齊深度] --> F
  S --> T
  Z --> T
  T -->|物件移位| F
  F -->|6DoF| G[GraspGen-X]
  G --> C[IK 與 cuMotion]
  N[nvblox ESDF] --> C
  C --> A[PhysX 抓取與放置]
  A -->|回待機後重拍| H
```

## 更換長條盒時的設定

| 情況 | 要更新或重新驗證的部分 |
| --- | --- |
| 相同商品、旋轉或移位 | 重新拍攝，更新遮罩與姿態，重算抓姿及路徑 |
| 同尺寸新包裝、同一分流盤 | 先單獨測試新文字提示，確認與其他類別不混淆。可沿用相同外形的姿態模型 |
| 長寬高改變 | 在[類別設定](../config/grounded_sam2.json)指定公尺單位的真實尺寸，重驗夾爪開口、接觸面、夾持方式、避障與盤位 |
| 新增品牌和分流盤 | 同時定義任務類別、目標盤、可用槽位、抓取順序與測試場景。固定十件展示仍會檢查開場類別數量 |
| 非長方體、軟袋或可變形商品 | 現有長方體姿態模型及剛體接觸假設需要另行評估 |

`prompts` 列出可競爭的文字描述，`objects` 列出要送入姿態估測的類別。盤、手臂及柱體只有提示詞，能協助排除易混淆的偵測。模型使用英文詞組，例如 `blue oreo snack package`、`orange potato chips packet` 和 `yellow cube`。同色方塊與盤子對比低，程式對模型找到的盤子再放大偵測一次。所有類別都來自 Grounding DINO，沒有 RGB 門檻或連通性分割。每個框交由 SAM 2.1 在原始解析度輸出遮罩。

[推論程序](../scripts/run_grounded_sam2.py)只接收 RGB 影像路徑與輸出目錄。類別和遮罩確定後，[主程式](../t701_pick/grounded.py)才用有效深度計算中心。開場使用 FoundationStereo 深度進行姿態估測及抓姿生成，回待機位後使用相機深度。辨識不到必要目標時，執行器會停止並留下紀錄。

## 重現模型驗證

按照[初次安裝](setup.md)準備 WSL 環境。在 Ubuntu 22.04 的專案根目錄執行下列命令。安裝程式會核對兩份模型權重的 SHA-256，不會改動 FoundationPose 環境。

```bash
bash scripts/setup_grounded_sam2_wsl.sh
~/t701-grounded/.venv/bin/python scripts/run_grounded_sam2.py \
    --image docs/results/attempt-15/head.png \
    --config config/grounded_sam2.json --output outputs/grounded/single-frame-01
```

單幀範例使用隨附的[第 15 輪頭部 RGB](results/attempt-15/head.png)，只產生 `predictions.json` 與遮罩。下圖是用目前設定重播同一張圖後，由主程式疊加的偵測框、分數與遮罩。

![第 15 輪開場的 12 個物件與各自的偵測框和實例遮罩](results/attempt-15/grounded-replay.png)

若已在本機錄製完整的十件分類，可在 Windows 的專案根目錄重播該輪影像。將第一個路徑換成本機輪次目錄，並指定新的輸出資料夾。

```powershell
python scripts/evaluate_grounded_sam2.py outputs/multi-object-sorting/attempt-14 outputs/grounded/replay-01 --replay
```

每次觀測另存 `grounded/overlay.png`、`grounded/instances.json`。框旁為 DINO 提示詞分數，編號依單張影像排序。任務身分由後續關聯確認。評估程式在推論完畢後才載入模擬真值，按照偵測框與物件幾何投影框的 IoU 一對一配對。IoU 至少 0.5 且類別相同才算配對成功。遮罩參考輪廓為忽略遮擋的長方體投影，已放置物件以穩定後姿態近似。

## 第 15 輪與提示詞調整

第 15 輪實際錄影使用 `orange potato chips snack package`，NMS 的 IoU 門檻為 0.38。當時 10 件均提起並正確入盤，平均落盤 XY 誤差 1.47 mm。開場與十次放置後的觀測中，藍方塊有一次重複偵測，沒有派給手臂。回放第 12 輪時還發現兩盒樂事一度被判成黃方塊。

目前預設使用 `orange potato chips packet`，NMS 的 IoU 門檻改為 0.30。以下數字來自重播頭部 RGB。第 12 與 14 輪用於調整設定。各輪共用相同的包裝與桌面配置。

| 設定與資料 | 配對成功 | 多餘偵測 |
| --- | ---: | ---: |
| [第 15 輪實際執行](results/attempt-15/grounded-simulation.json) | 132 / 132 | 1 |
| [調整後重播第 15 輪](results/attempt-15/grounded-replay.json) | 132 / 132 | 0 |
| 調整後重播第 11、12、14 輪 | 396 / 396 | 0 |

每張圖有 12 個實例，44 張共 528 次觀測，包含相同物件在不同時間點的影像。調整後只重跑了感知，未重新執行整輪物理取放。可對照[錄影當時的設定](results/attempt-15/grounded_sam2.json)與[目前預設](../config/grounded_sam2.json)。

另測通用詞組 `rectangular snack package`，搭配原有方塊與盤子提示時，在第 14 輪開場找到六盒，在先前雙盒分類的第 15 至 17 輪各只找到一盒。因此通用詞組仍需針對新場景調整。與已知盒相同外形、尺寸的新商品有機會共用姿態模型。這輪沒有測試第三種品牌。
