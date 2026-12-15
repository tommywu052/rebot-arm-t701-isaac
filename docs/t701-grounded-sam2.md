# Grounding DINO 與 SAM 2.1 物件辨識

Grounding DINO 依文字提示在頭部 RGB 影像中找出物件，輸出類別、偵測框與分數。SAM 2.1 為每個框產生遮罩，FoundationPose 再結合 RGB、深度與物件模型估算 6DoF 姿態。

| D435i 原始影像 | 偵測框、分數與遮罩 |
| --- | --- |
| ![第 15 輪開場](results/attempt-15/head.png) | ![重播辨識出 12 件物品](results/attempt-15/grounded-replay.png) |

第 15 輪共拍攝 11 張影像，每張有 12 件物品。調整提示詞與重疊框篩選門檻後，僅重播影像，未重跑取放。

| 驗證 | 正確配對 | 多餘偵測 |
| --- | ---: | ---: |
| [原始模擬](results/attempt-15/grounded-simulation.json) | 132/132 | 1 |
| [調整後重播](results/attempt-15/grounded-replay.json) | 132/132 | 0 |

[第 15 輪影片](media/T701_dynamic_highlights.mp4) · [文字提示與尺寸](../config/grounded_sam2.json) · [安裝腳本](../scripts/setup_grounded_sam2_wsl.sh) · [推論程式](../scripts/run_grounded_sam2.py)
