# T701 三相機視覺分類放盤

程式入口為 `scripts/run_snack_sorting.py`；技能登錄在 `config/t701_skills.json`，四份可重用的 Codex 技能來源在 `skills/t701-*`。

## 資料流

1. 頭部理想 D435i 雙目渲染 → FoundationStereo 光軸 Z 深度。
2. 頭部 RGB 和文字提示 → [Grounding DINO 偵測框與 SAM 2.1 實例遮罩](t701-grounded-sam2.md)。舊版驗證使用桌面深度與包裝顏色分類。
3. RGB、選定深度、遮罩、內參與盒身網格 → FoundationPose 6D 姿態。
4. 分割後實測點雲（世界 Z 向上）與 T701 夾爪掃掠體積 → GraspGen-X diffusion／GraspMoE 候選與分數。避免用可能上下顛倒的對稱物件座標系充當場景座標。
5. 候選座標轉成 T701 TCP；以 FoundationPose 修正接觸中心，保留候選朝向；SDK IK 篩選兩指對稱解。
6. cuMotion 規劃接近、下降、閉爪、抬升、搬運、下降、開爪及退回；規劃結果以原始三角網格檢查。
7. 接近後以各自腕部 D405 的深度確認預期物件存在，再下降。執行時用實測關節狀態與 0.1 秒預看狀態做網格碰撞檢查。
8. PhysX 接觸抓取；以物件實際抬升與放盤位置評估，沒有固定物件到夾爪、瞬移或吸附。

Oreo 放黃色盤，洋芋片盒放綠色盤。系統依偵測類別選盤，依估計位置分配手臂。跨側放置仍須通過 IK 與碰撞檢查。

## 重跑

```powershell
python scripts/start_sdk_service.py --port 18712
$env:PYTHONNOUSERSITE = '1'
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s scripts/run_snack_sorting.py --headless --yaw 20 15 --output outputs/snack-sorting/new-trial
python scripts/summarize_snack_sorting.py
```

每回合使用新的 `trial-*` 目錄，避免覆寫先前結果。`--depth-source rgbd` 可跑理想渲染深度對照。[初次安裝](setup.md)時，在 WSL Ubuntu-22.04 執行 `scripts/setup_foundation_wsl.sh`、`scripts/setup_grounded_sam2_wsl.sh` 與 `scripts/download_foundation_weights.sh`。偵測與分割使用 `$HOME/t701-grounded/.venv`，其餘模型使用 `$HOME/t701-vision/.venv`。FoundationPose 權重位於 `external/FoundationPose/learning/weights`。

Windows 的 CAD 條件產生與報表工具使用 `requirements-vision.txt`；安裝後執行 `python scripts/prepare_t701_graspgenx.py` 產生夾爪條件。固定版本的三組驗證規格在 `config/snack_validation_cases.json`，由 `python scripts/run_snack_validation.py` 依序執行；每個輸出目錄已存在時會拒絕覆寫。

投影寬度修正版使用 `config/snack_validation_cases_v2.json`（與初版相同三組位置／角度），以 `--cases` 指定。初版三組的 2/3 結果另保留為 `outputs/snack-sorting/validation_v1.json`、`validation_cases_v1.csv`。兩個版本的候選篩選差異保留在原始結果與來源 SHA256，不能混算成同一版本的成功率。

關節分支修正版使用 `config/snack_validation_cases_v3.json`，仍為原來三組位置／角度。若目前姿態找不到 IK，改從關節中點／既有參考姿態先解抓取點，再沿同一分支解接近點，並保留該組接近關節解。接近／搬運／退回由 cuMotion 在完整物理關節限位內規劃；下降與抬升仍使用受控路徑，所有階段保留網格檢查。較大的關節變化會增加段落時間。v2 的完整結果保存在 `validation_v2.json` 與 `validation_cases_v2.csv`。

## 驗證與產物

`outputs/snack-sorting/validation.csv` 是 Excel 可直接開啟的 UTF-8 BOM 表格；`validation.json` 保留全部回合和逐物件記錄；`environment.json` 記錄版本、Git commit 與模型 SHA256。

每回合保留 `sorting_report.json`、四視窗 `t701_snack_sorting.mp4`、頭部雙目觀測、兩腕 RGB／深度、相機轉換、逐階段照片、模型 log、候選與 native cuMotion 呼叫。影片顯示模擬時間，模型載入／推論耗時另外記錄，不能當成即時運作速度。

成功條件：兩盒皆實際抬升至中心 Z > 176 mm；放置中心 XY 距目標 < 35 mm、Z 誤差 < 12 mm，並通過物件在指定盤內的檢查。表格保留所有啟動、模型、IK、規劃、抓取及放置失敗，不從成功率分母刪除。

## 適用範圍

這是 Isaac Sim 的理想三相機原型。頭部 RGB 暫與左目重合、雙目基線暫用 50 mm，兩腕相機固定於各自 joint7；沒有實機 D435i／D405 內外參、紅外投射器、鏡頭失真與深度雜訊標定，因此不代表實機驗證。

FoundationPose 目前使用與現有紙盒實體一致的 90×37.4×32 mm 無貼圖網格，姿態評估需處理 180° 幾何對稱。GraspGen-X 的掃掠條件來自原 T701 CAD 遠端 25 mm 接觸區，名義開口 75 mm；SDK 初篩使用有界迭代預算，拒絕代表此搜尋預算內未取得解，不代表數學上不可達。現階段篩選近垂直接近，閉爪方向以盒子投影寬度 ≤65 mm 判斷，預留 10 mm 開口間隙；尚未宣稱任意 6D 抓取涵蓋率。

模型來源：[FoundationStereo](https://github.com/NVlabs/FoundationStereo)、[FoundationPose](https://github.com/NVlabs/FoundationPose)、[GraspGen-X](https://github.com/NVlabs/GraspGenX)。
