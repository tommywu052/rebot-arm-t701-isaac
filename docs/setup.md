# 重跑 T701 三相機分類展示

[回到展示與數據](../README.md) · [多物件場景與規劃細節](t701-multi-object-sorting.md)

觀看[第 15 輪動態展示](media/T701_dynamic_highlights.mp4)與[逐件結果](results/attempt-15/final_validation.csv)不需要安裝模擬器。以下步驟包含目前執行器所需的偵測與分割模型。程式只啟動離線運動學與模擬，無需連接機器人。

## 環境與檔案

| 位置 | 本次配置 |
| --- | --- |
| Windows x86-64 | Isaac Sim 6.0.1 獨立版、系統 Python 3.12、Git、FFmpeg 與 FFprobe。錄影標籤使用微軟正黑體 `msjh.ttc`。 |
| 原生規劃 | cuMotion 1.1.0 Windows CUDA 13.0 版，獨立環境 `outputs/envs/cumotion` |
| WSL2 Ubuntu-22.04 | `python3.10-venv`、`uv`、Git LFS、CUDA Toolkit 12.8、C++ 工具鏈、Eigen3、Boost system / program_options、OpenGL / EGL 開發函式庫 |
| WSL 運動學 | `$HOME/.venvs/t701-sdk-py310`，Python 3.10，T701 SDK、Pinocchio、Coal、OSQP |
| WSL 視覺 | `$HOME/t701-vision/.venv`，Python 3.11、PyTorch 2.11.0 + cu128 |
| WSL 物件偵測與分割 | `$HOME/t701-grounded/.venv`，Grounding DINO Base 和 SAM 2.1 Hiera Large。參見[模型安裝與驗證](t701-grounded-sam2.md) |
| WSL 建圖 | `$HOME/t701-nvblox/.venv`，Python 3.10、PyTorch 2.9.1 + cu128、nvblox_torch 0.0.10.dev1 + cu12ubuntu22 |

本次使用 RTX PRO 6000 Blackwell。視覺建置與推論腳本中的 `TORCH_CUDA_ARCH_LIST=12.0` 和 `/usr/local/cuda-12.8` 對應這台機器。若使用其他 GPU，需核對架構、編譯工具與驅動版本。此處列出實際測試環境，沒有測定最小顯存需求。

專案放在 Windows 磁碟，WSL 透過 `/mnt/` 存取同一份檔案。下列指令均以專案根目錄為起點。`external/` 與 `outputs/` 由本機建立，版本庫不含上游模型、權重、SDK、完整影片與大型 USD。

## 1  準備 Windows 與 T701 資產

在 PowerShell 執行。建議使用獨立的 Python 3.12 虛擬環境，避免把報表相依套件裝入 Isaac Sim。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-vision.txt pytest
python scripts/fetch_assets.py
python scripts/prepare_urdf.py
python scripts/prepare_t701_graspgenx.py
python -m pytest -q tests
./scripts/setup_cumotion.ps1
```

[資產下載程式](../scripts/fetch_assets.py) 固定 Seeed SDK 版本並核對 SHA-256。[cuMotion 安裝程式](../scripts/setup_cumotion.ps1) 下載固定版套件、驗證雜湊，再產生 T701 URDF、XRDF 與初始碰撞球。此流程讀取 `ros2_ws/src/t701_moveit_config/config/` 的設定檔，無需啟動 ROS 節點。

首次建置還要產生密集手指與腕部幾何。兩份檔案會在模擬啟動時讀取。產生器會拒絕覆寫現有輸出。

```powershell
$cu = './outputs/envs/cumotion/Scripts/python.exe'
& $cu scripts/prepare_dense_gripper_spheres.py
& $cu scripts/prepare_dense_gripper_spheres.py --links l_joint7_link r_joint7_link --pitch 0.005 --output outputs/assets/cumotion/world_wrists_5mm.json
```

## 2  準備 WSL2 視覺與離線 SDK

在上述專案根目錄開啟 Ubuntu-22.04 的 Bash，確認 `pwd` 指向同一份專案。以下 clone 指令供首次建置使用，已安裝的環境可先核對各儲存庫版本。請依上游條款取得並使用各模型與權重。

```bash
bash scripts/setup_wsl_sdk.sh

git clone https://github.com/NVlabs/FoundationStereo.git external/FoundationStereo
git -C external/FoundationStereo checkout 6e8806816b533e4d13ddbb95ffa907b797060a62
git clone https://github.com/NVlabs/FoundationPose.git external/FoundationPose
git -C external/FoundationPose checkout a1b694b83e633c2cb6115b9063d940a687759392
git clone https://github.com/NVlabs/GraspGenX.git external/GraspGenX
git -C external/GraspGenX checkout 16349a5c5d5cea1da6c3b0541d60c8312f0b0db6

bash scripts/setup_foundation_wsl.sh
bash scripts/setup_grounded_sam2_wsl.sh
bash scripts/download_foundation_weights.sh
```

[視覺安裝腳本](../scripts/setup_foundation_wsl.sh) 編譯 nvdiffrast、PyTorch3D 和 FoundationPose 的 C++ 模組。下載後檢查以下模型檔案，避免將 Git LFS 指標誤當成權重。

| 模型 | 必備檔案 |
| --- | --- |
| FoundationStereo | `$HOME/t701-vision/stereo-weights/23-51-11/` 下的 `cfg.yaml` 和 `model_best_bp2.pth` |
| FoundationPose | `external/FoundationPose/learning/weights/` 下的 `2023-10-28-18-33-37/model_best.pth` 和 `2024-01-11-20-02-45/model_best.pth` |
| GraspGen-X | `$HOME/t701-vision/graspgenx_checkpoints/release/` 下的 `gen/epoch_736.pth` 與 `dis/epoch_1056.pth` |

## 3  準備 WSL2 的 nvblox

建圖與視覺模型採用不同版本的 PyTorch。下列指令使用[這次測試的 Linux wheel](https://github.com/nvidia-isaac/nvblox/releases/tag/v0.0.10)。該檔名與套件內部的 `dev1` 版本標記不同，僅在安裝這個 wheel 時設定 `UV_SKIP_WHEEL_FILENAME_CHECK`。

```bash
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$HOME/t701-nvblox"
uv venv --python 3.10 "$HOME/t701-nvblox/.venv"
py="$HOME/t701-nvblox/.venv/bin/python"
uv pip install --python "$py" torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
wheel="https://github.com/nvidia-isaac/nvblox/releases/download/v0.0.10/nvblox_torch-0.0.10+cu12ubuntu22-py3-none-linux_x86_64.whl"
UV_SKIP_WHEEL_FILENAME_CHECK=1 uv pip install --python "$py" "$wheel" numpy==1.26.4 scipy pillow matplotlib opencv-python==4.11.0.86
LD_LIBRARY_PATH=/usr/lib/wsl/lib "$py" -c 'import torch, nvblox_torch; from nvblox_torch.mapper import Mapper; print(torch.__version__, nvblox_torch.__version__, torch.cuda.is_available())'
```

## 4  執行與判讀

回到 Windows PowerShell，使用步驟 1 的 Python 環境。若安裝位置不同，修改 `$isaac`。`T701_HOST_PYTHON` 指向裝有 Matplotlib、Plotly 的主機 Python，負責輸出 3D 點雲圖。SDK 服務只在本機提供離線查詢。

```powershell
python scripts/start_sdk_service.py --port 18712
$env:T701_HOST_PYTHON = (Get-Command python).Source
$isaac = 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat'
$run = 'outputs/multi-object-sorting/attempt-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PYTHONNOUSERSITE = '1'
& $isaac -s scripts/run_multi_object_sorting.py --headless --output $run
Remove-Item Env:PYTHONNOUSERSITE
Get-Content "$run/sorting_report.json" -Raw | ConvertFrom-Json | Select-Object status, placed_count, whole_task_preflight_passed
```

若只想驗證場景與分割，可另用一個新輸出目錄加上 `--capture-only`。`--depth-source rgbd` 可改用模擬原生深度做比較，預設為 `stereo`。執行入口已包含在版本庫內，只有修改共用場景或產生器後才需執行 `python scripts/build_multi_runner.py`，請在沒有模擬執行時進行。

`whole_task_preflight_passed` 只代表整輪路徑規劃通過。要確認完成，檢查 `status=passed`、`placed_count=10`、兩個干擾方塊的 `left_on_table` 與 `unknown_obstacle_evaluation.passed`。提起門檻為中心 Z 高於 176 mm。盤內判定使用八個角點、每側 4 mm 內縮與 2 mm 公差，落盤高度誤差須小於 8 mm。

<a id="evaluation"></a>

## 5  評估與彙整

成功執行後在同一個 PowerShell 接續操作，保留 SDK 服務，讓離線對照程式查詢碰撞。若使用新終端機，先將 `$run` 設成要評估的那一輪路徑。

```powershell
python scripts/evaluate_multi_perception.py $run
python scripts/evaluate_multi_avoidance.py $run
python scripts/polish_multi_sorting_video.py $run
python scripts/package_multi_sorting_review.py
```

- `$run/nvblox/pointcloud/T701_nvblox_3d.html` 在建圖時產生，可切換 RGB-D、TSDF 表面、局部及工作區 ESDF。
- `$run/avoidance_comparison.csv` 將原規劃與未執行的關節線性插值對照。影片紅虛線是另一種參考，即 TCP 在三維空間的直線。
- `outputs/multi-object-sorting/review/review.html` 可播放完整影片。彙整程式依目錄名稱選取最後一個通過的靜態回合，`attempts.csv` 保留失敗和未執行的輪次。要測試移動 Oreo 和新增障礙柱，請依[動態模式](t701-dynamic-sorting.md#重現方式)執行與彙整。
- [第 11 輪摘要](results/attempt-11/summary.json) 記錄原執行器、ESDF、輸入影片和節選影片的 SHA-256、節選影格與環境資訊。公開版已將使用者目錄改為從 WSL 讀取，保留原始實驗的執行器雜湊供追溯。

## 參考實作

- [T701 SDK](https://github.com/Seeed-Projects/reBot-Arm-T701-SDK) 和 [cuMotion 1.1.0](https://github.com/nvidia-isaac/cumotion/releases/tag/v1.1.0)
- [FoundationStereo](https://github.com/NVlabs/FoundationStereo)、[FoundationPose](https://github.com/NVlabs/FoundationPose)、[GraspGen-X](https://github.com/NVlabs/GraspGenX)
- [nvblox](https://github.com/nvidia-isaac/nvblox) 與 [Isaac ROS 4.6 操作範例](https://nvidia-isaac-ros.github.io/v/release-4.6/reference_workflows/isaac_for_manipulation/tutorials/tutorial_e2e.html)
