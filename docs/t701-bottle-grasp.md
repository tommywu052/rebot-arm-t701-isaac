# T701 水瓶抓取與 Oreo 同盤取放

水瓶無需預建 Mesh。T701 用頭部 D435i 的深度影像與 SAM 2.1 遮罩建立點雲，估算橫躺瓶身的位置與方向。Oreo 則由 FoundationPose 搭配盒形模型定位。兩者都用 GraspGen-X 產生抓姿、cuMotion 規劃路徑。

| [橫躺水瓶入籃（03:13）](media/t701-bottle-grasp.mp4) | [水瓶與 Oreo 同盤（01:06）](media/t701-bottle-oreo-mixed.mp4) |
| --- | --- |
| [![水瓶點雲](media/t701-bottle-grasp.jpg)](media/t701-bottle-grasp.mp4) | [![右臂將 Oreo 放到水瓶旁](media/t701-bottle-oreo-mixed.jpg)](media/t701-bottle-oreo-mixed.mp4) |
| 5 種角度成功入籃，涵蓋 −90° 與 +90°。 | 右臂先放水瓶再放 Oreo，落點誤差分別為 **1.96 mm**、**0.90 mm**。 |
| [繁中字幕](media/t701-bottle-grasp.srt) · [水瓶點雲](results/bottle/trial-01.ply) | [繁中字幕](media/t701-bottle-oreo-mixed.srt) · [水瓶點雲](results/bottle/mixed-03.ply) |

Isaac Sim 共 9 次開發試驗，6 次完成取放，3 次在動作前中止。影片收錄成功試次。

[全部試次](results/bottle/validation.csv) · [IK 對照](results/bottle/ik-comparison.csv) · [原始數據](results/bottle/) · [執行程式](../scripts/run_bottle_sorting.py)
