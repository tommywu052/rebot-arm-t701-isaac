# T701 橫躺水瓶抓取與 Oreo 同盤取放

水瓶無需預建 Mesh。[執行器](../scripts/run_bottle_sorting.py)用一張頭部 RGB-D 影像、相機標定與已知桌高估算瓶身位置和外形。收納籃與淺盤的位置和尺寸已知。Oreo 沿用 FoundationPose 與盒形模型。實驗使用 Isaac Sim 6.0.1 與模擬 SDK。

| [五種角度的水瓶入籃（03:13）](media/t701-bottle-grasp.mp4) | [先放水瓶，再放 Oreo（01:06）](media/t701-bottle-oreo-mixed.mp4) |
| --- | --- |
| [![從頭部 RGB-D 取得水瓶點雲](media/t701-bottle-grasp.jpg)](media/t701-bottle-grasp.mp4) | [![右臂將 Oreo 放到水瓶旁](media/t701-bottle-oreo-mixed.jpg)](media/t701-bottle-oreo-mixed.mp4) |
| [繁中字幕](media/t701-bottle-grasp.srt) · [水瓶點雲（8,316 點）](results/bottle/trial-01.ply) | [繁中字幕](media/t701-bottle-oreo-mixed.srt) · [水瓶點雲（8,061 點）](results/bottle/mixed-03.ply) |

## 實測結果

影片收錄 6 次成功的物理模擬，搭配中文合成旁白與字幕。[全部 9 次開發試驗](results/bottle/validation.csv)包含調整程式前的中止紀錄。各試次使用的版本與情境有差異，不能用來估算任意角度的成功率。

| 影片起點 | 試次 | 水瓶起始角度 | 物件 | 抬升高度 | 落點 XY 誤差 | 最小內壁餘隙 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 入籃 00:00 | trial-01 | −37.03° | 水瓶 | 105.83 mm | 10.42 mm | 18.32 mm |
| 入籃 00:40 | trial-02 | +43.32° | 水瓶 | 105.76 mm | 3.07 mm | 34.45 mm |
| 入籃 01:18 | trial-04 | +90° | 水瓶 | 105.78 mm | 3.24 mm | 35.02 mm |
| 入籃 01:55 | trial-05 | −90° | 水瓶 | 105.91 mm | 2.08 mm | 10.90 mm |
| 入籃 02:32 | trial-06 | −14.12° | 水瓶 | 105.77 mm | 2.75 mm | 15.22 mm |
| 同盤 00:00 | mixed-03 | +12.37° | 水瓶 | 95.70 mm | 1.96 mm | 26.51 mm |
| 同盤 00:34 | mixed-03 | 同一場景 | Oreo | 95.79 mm | 0.90 mm | 12.36 mm |

落點誤差採物件靜止後中心與各自規劃落點的水平距離。部分抓姿會調整籃內落點，資料另列水瓶與籃中心的距離。最小內壁餘隙取最後一秒的包圍盒與內壁間距。

三次中止都發生在動作前。首次 −90° 測試 `trial-03` 在 cuMotion 初始化時發生 CUDA 錯誤，重跑 `trial-05` 通過。`mixed-01` 在 Oreo 放置下降路徑預測到夾爪與水瓶預留區重疊，`mixed-02` 在取 Oreo 下降時遇到無效的關節目標。調整夾距後，`mixed-03` 完成兩件取放。

[判定條件與逐次結果](results/bottle/validation.json) · [2,759 筆動作取樣](results/bottle/timeseries.csv) · [影片章節與 SHA-256](results/bottle/videos.json)

## 資料如何流動

| 步驟 | 這次的輸入與輸出 |
|---|---|
| Grounding DINO → SAM 2.1 | 文字提示 water bottle with a handle 和頭部 RGB 產生偵測框及遮罩。只接受一個明確目標。SAM 分數是模型預測的 IoU。 |
| 遮罩 → 點雲 | 將遮罩內的有效光軸深度依內參反投影，以外參轉入世界座標並排除桌面。保留單視角可見點，輸出 cloud.ply。 |
| GraspGen-X | 輸入點雲及 T701 夾爪掃掠體積。GraspMoE 產生 160 個 diffusion 和 540 個 OBB 候選。依分數排序，保留靠近垂直方向、投影夾寬不超過 65 mm、接觸點修正不超過 35 mm 的候選。 |
| 接觸與放置 | 用點雲中段擬合接觸桌面的橫向圓柱，從完整瓶身區段估算接觸中心，避開提把。保留候選方向，允許平行夾爪對稱翻轉。SDK 求解取放端的關節姿態。 |
| cuMotion | 以點雲估計包圍盒及 TCP 相對變換，更新搬運碰撞範圍。全程規劃後以原機器人網格和水瓶包圍盒檢查路徑。執行時每 0.1 秒左右再檢查實測關節及前瞻狀態。 |
| PhysX | 以接觸和摩擦夾持。場景剛體在起始時生成，沒有焊接或跟隨手臂的位姿指令。剛體真值僅用於記錄與事後驗證。 |

## 可重現範圍

- 水瓶依參考照片用圓柱和膠囊體構成，假設空瓶長 200 mm、直徑 58 mm、質量 160 g。桌高 100 mm，籃子內長 276 mm、內寬 186 mm、壁高 60 mm。使用右臂，最大夾爪開口 75 mm。
- 每個種子從均勻分布抽取初始中心 X 320 至 370 mm、Y −210 至 −130 mm 及偏航角 ±90°。長軸水平，提把起初平行桌面。可用 --yaw 指定邊界測試，保留種子決定的 XY。各種子代表個別情境，無法推論全範圍成功率。
- D435i 與兩台 D405 都是理想化模擬相機。抓姿取自頭部對齊深度及 RGB。腕部用於錄影。此實驗沒有持續追蹤、動態重規劃或對未知籃子的辨識。
- 適用形狀為有可見圓柱瓶身、橫躺於已知平面的單一剛體。透明、裝液、可變形或非圓柱容器仍需另外驗證。

## 負角度與逆運動學

在右臂 TCP 固定於 (320, −196, 132.5) mm、垂直預抓高度增加 106 mm 的測試中，−14° 可在接觸處求解。沿用同一夾爪方向向上時，預抓點近似幾何解中關節餘量最大的一組需要 J6 約 −0.871 rad、J7 約 3.222 rad。對應界限是 −0.7854 rad 和 3.140 rad。近似幾何初值只能用來診斷，不能證明全部姿勢無解。舊流程在此特例翻轉手指後改用關節中點初值，也能解出兩個取物端點。

1. 由夾爪對稱性，在原始 GraspGen-X 候選和繞接近軸翻轉 180° 的等價姿態間尋找解。手臂關節極限不變。
2. 從 URDF 取得肩、肘、腕長度，沿手肘可落在的圓周取樣。初算時忽略 0.75 mm 偏置，最終仍用原廠 SDK 的完整運動學求解。
3. 分別搜尋低肘與高肘。每段垂直路徑取 25 個高度，以動態規劃連接符合關節限制的初值，偏好角度變化小且離極限較遠的序列。相鄰初值的關節向量距離需小於等於 0.13 rad。SDK 解的任一相鄰單關節跳動超過 0.15 rad 即退回。
4. 保留同一組關節序列做下降及反向提起。放置姿態可掉頭，必要時在籃內偏移落點或增加釋放高度，讓放置端也有可行解。釋放後距籃中心及距規劃落點分欄記錄。
5. 所有路段均交由 cuMotion 規劃，並通過原機器人碰撞網格檢查後才送至模擬器。

用 [check_bottle_ik.py](../scripts/check_bottle_ik.py) 可獨立重跑固定位置的 14 組測試。舊方法有 9 組解出預抓與接觸端點，新方法有 14 組通過 25 個高度的連續性檢查。這項測試未執行物理抓取。[IK 對照表](results/bottle/ik-comparison.csv) · [SDK 關節序列](results/bottle/ik-comparison.json)

## Oreo 和水瓶共用一個淺盤

加入 `--mixed` 會使用同一張頭部影像的兩個遮罩。水瓶走點雲流程，Oreo 由 FoundationPose 估測六自由度姿態並套用 90 × 37.4 × 32 mm 的盒形模型。兩者分別用 GraspGen-X 及 cuMotion，右臂先放水瓶再放 Oreo。兩段在第一次動作前完成規劃。放完水瓶後，預先保留的水瓶區域用於 Oreo 路徑避障。此模式固定指派一瓶一盒，沒有自動加入新物件或啟用十件分類的 nvblox 持續更新。

淺盤內部 276 × 257 mm，壁高 18 mm。水瓶落點 (330, −365) mm，Oreo 落點 (250, −485) mm。接近 Oreo 的過程中將夾距收至 58 mm，鬆爪時開至 55 mm，退回待命位置後再開到 75 mm。模型辨識、原始規劃失敗及重跑的結果各自保存在獨立資料夾。影片合輯收錄成功的物理示範，所有試次均保留在驗證表中。

## 如何重跑

依[環境建置](setup.md)準備 Windows Isaac Sim、FFmpeg、WSL Ubuntu-22.04 的視覺環境、GraspGen-X 權重與 T701 資產。使用 PowerShell 在專案根目錄執行。每輪指定新的輸出目錄。

~~~powershell
python scripts/start_sdk_service.py --port 18712
$env:T701_SDK_PORT='18712'
$env:T701_HOST_PYTHON=(Get-Command python).Source
$isaac='C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat'
$root='outputs/bottle-replay'
$env:PYTHONNOUSERSITE='1'
try {
    & $isaac -s scripts/run_bottle_sorting.py --headless --seed 712 --output "$root/trial-01"
    & $isaac -s scripts/run_bottle_sorting.py --headless --seed 734 --mixed --output "$root/mixed-03"
} finally {
    Remove-Item Env:PYTHONNOUSERSITE
}
~~~

上述指令各跑一個場景。其餘隨機試次使用種子 710 和 722。邊界測試使用 `--seed 724 --yaw 90` 及 `--seed 724 --yaw -90`。逐輪合成後，再彙整同一根目錄的試次。

~~~powershell
python scripts/render_bottle.py "$root/trial-01"
python scripts/render_bottle.py "$root/mixed-03"
python scripts/check_bottle_ik.py $root
python scripts/summarize_bottle.py $root
python scripts/review_bottle.py $root
~~~

在瀏覽器開啟該目錄的 `review.html` 查看各輪影片和 IK 對照表。保留各試次子目錄，播放器會讀取本機相對路徑。重跑會產生視覺疊圖影片，中文旁白為此次展示另加的解說。

若只想核對已發布的數據，安裝 Python 測試相依套件後執行 `python -m pytest -q tests/test_bottle_grasp.py -k published`。這項測試使用隨附的時序資料重新計算放置判定，不需啟動 Isaac Sim。

錄影保留實際相機畫面，辨識、點雲和抓姿段落使用開場觀測定格。候選示意只抽取部分模型姿態，綠色顯示接觸點修正後的選中 TCP，青色路徑由記錄的關節值經 SDK 正向運動學計算。

## 如何判讀

水瓶要求提起至少 60 mm，搬運時抬升量全程取樣至少 70 mm，下降結束時中心距籃中心（混合時為指定落點）小於 30 mm 且仍高於原位 10 mm。鬆爪後最終夾距須超過 70 mm，最後一秒整個瓶子包圍盒的 XY 投影在籃內，中心支撐高度誤差低於 3 mm，相對末幀位移低於 2 mm、旋轉小於 3°。混合測試另查 Oreo 提起、搬運、落底、盒體全在盤內、最終距目標小於 25 mm、夾爪開啟和末秒位移。檢查數值來自 15 Hz 的模擬取樣。幾何檢查不代表實機接觸力驗證。

validation.csv 為各輪摘要，validation.json 保留完整試次與判定，timeseries.csv 包含瓶身位姿、TCP、夾距和右臂關節。另存每輪的模型輸出、原生規劃請求和點雲。僅擷取場景的預覽列於 capture_only，不計入端到端試次。
