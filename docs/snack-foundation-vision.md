# T701 Oreo／洋芋片盒視覺抓取開發

此頁保留初版擷取介面與當時的限制。模型環境及權重現已建立；目前完整流程、三相機介面與實際驗證產物請見 [T701 三相機視覺分類放盤](t701-vision-sorting.md)。

目標：頭部附近 D435i → FoundationStereo 深度 → FoundationPose 物件姿態 → 物件座標系抓取候選 → SDK IK／cuMotion／碰撞檢查 → PhysX 抓取驗證。

現有 `dual_plan.py` 的 `build_plan` 仍使用固定 `TOOL_DOWN`。舊 snack-boxes 流程只定位盒頂，不能當作 FoundationPose 或可變朝向抓取的成果。新入口獨立，不會變更既有 GR00T 資料與基準。

## 已提供的入口

在專案根目錄執行：

```powershell
$env:PYTHONNOUSERSITE = '1'
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s scripts/capture_snack_rgbd.py --headless
```

擷取實際現有的 `cookie_carton.usda`、`chip_carton.usda`，預設旋轉 +30°、−35°；沒有用方塊代替目標。輸出在 `outputs/snack-vision/capture`，包含左右影像、左目對齊的理想 Z 深度、內外參及場景。`evaluation_ground_truth.json` 單獨存放，推論入口不讀取它。

目前是理想雙目原型：50 mm 為指定的名義基線，RGB 暫與左目重合，頭部位置為暫定值。它不是 D435i 的完整感測器模擬，沒有模擬紅外線投射器、噪聲、RGB／IR 基線與失真。實機須用該台 D435i 的 CameraInfo、左右目外參與頭部安裝標定取代。頭部關節移動時也必須以影像時間戳查詢 TF。

## 真正模型推論

需分別在可用的 Linux CUDA 環境安裝 [FoundationStereo](https://github.com/NVlabs/FoundationStereo) 與 [FoundationPose](https://github.com/NVlabs/FoundationPose) 的官方相依套件及權重。兩者上游有同名 `Utils` 模組，因此使用分開程序。以下路徑均為 Linux 範例，請替換為實際位置。

```bash
python scripts/run_snack_foundation.py stereo \
  --repo /opt/FoundationStereo \
  --checkpoint /opt/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth \
  --capture /path/to/outputs/snack-vision/capture \
  --output /path/to/outputs/snack-vision/stereo

python scripts/run_snack_foundation.py pose \
  --repo /opt/FoundationPose \
  --capture /path/to/outputs/snack-vision/capture \
  --depth /path/to/outputs/snack-vision/stereo/depth_m.npy \
  --mask /path/to/masks/oreo.png --mask /path/to/masks/chips.png \
  --output /path/to/outputs/snack-vision/pose-stereo
```

遮罩應來自人工影像標註或分割模型，兩張均為 640×480、物件為非零的二值圖；不可從模擬物件真值產生而宣稱完成物件辨識。第一版尚未整合 SAM 或語意偵測。省略 `--depth` 可跑理想 RGB-D 對照，輸出到不同資料夾。

FoundationPose 使用與現有實體盒身一致的 90×37.4×32 mm 無貼圖網格。這會有幾何對稱造成的正反面歧義，不應宣稱辨識了包裝正面。抓取候選沿估計的短邊閉爪、工具 +X 朝下，允許盒子在桌上旋轉；傾斜超過 15° 會拒絕。這是桌面抓取候選，並非任意姿態抓取器。

## 尚未驗證的階段

本輪環境檢查未找到 FoundationPose／FoundationStereo 安裝與權重。模型入口已依官方 API 撰寫，但尚未完成 GPU 推論整合測試。`pose_candidates` 也不代表抓取成功。

後續必須把候選旋轉傳入 IK／cuMotion，補齊旋轉盒身與持物碰撞表示、接近方向檢查，再執行 PhysX 抓放。現有 `build_plan` 不能直接套用新的位置而保留 `TOOL_DOWN`，否則仍是固定方向。ROS 相機影像／CameraInfo／TF 發佈與姿態訂閱也尚未串接。

驗收應包含固定的多組平移與 yaw 樣本、兩種深度來源的有效比例／誤差、對稱感知姿態誤差、規劃成功率、實際抬升及放置成功率。所有失敗均須保留；真值只在評估階段讀取。

離線座標與深度測試：`python -m pytest -q tests/test_foundation_vision.py`。
