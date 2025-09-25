# 3D-IC 热感知芯粒布局优化（Simulated Annealing + HotSpot）

## 快速开始

使用脚本运行（日志固定写到 `output/run.log`，每次覆盖）：

```bash
/home/yi/chip/run_opt.sh --case /home/yi/chip/ATPlace_pub/cases/Case6 --iterations 2000
# 或
/home/yi/chip/run_opt.sh --all-cases --iterations 1000
# 快速调参（关闭 HotSpot）
/home/yi/chip/run_opt.sh --case /home/yi/chip/ATPlace_pub/cases/Case7 --iterations 300 --no-hotspot
```

输出文件：
- `output/CaseX/CaseX.positions` 最终布局
- `output/CaseX/*_temp.steady` HotSpot 温度结果（查看峰值温度）
- `output/run.log` 运行日志（覆盖写入）

## 算法总览（通俗版）
- 目标：同时让连线更短（HPWL）并把峰值温度压低。
- 做法：先对高功耗模块做“强力分散”，再用“模拟退火”不断尝试更好的摆放（包含移动、旋转、换层、跳跃式邻域），定期用 HotSpot 校准真实温度，始终保证不重叠、离边界≥100µm、芯粒间距≥100µm。

## 关键技术点
- 多目标成本：`total = w_hpwl * HPWL + w_thermal * Thermal + ThermalProxy`
  - 动态权重：温度高时加大热权重，温度低后回到线长优先。
  - ThermalProxy：基于功耗密度、相邻高功耗距离、边缘吸引等的快速热代理。
- 模拟退火（SA）：
  - 邻域：小步移动、换层、旋转、跳跃式邻域（直接跳到合法随机位置）。
  - 自适应接受：早期允许少量热退步避免卡住，后期逐步收紧。
  - HotSpot抽样评估：隔一定迭代跑一次 HotSpot，其余用缓存与代理，提速。
- 合法化与合规修补：每步保持/收尾强制满足边界、间距、无重叠，保存前再次修补，确保永远合法。

## TAP-2.5D 思路参考
- 结合“跳跃邻域 + 近邻微调”混合搜索，快速破除热聚集，再细抠线长。
- 基于 occupation grid 的占用检测与快速合法位置搜索。
- 自适应接受概率与操作比例：高温阶段提升“换层/跳跃”占比。

## 我们的工程化增强
- 多轮“强力热分散”预处理（温度高时触发），显著降低初始峰温。
- 热非退化约束：阶段性限制温度恶化比例，控制搜索稳定性。
- 动态节流 HotSpot：减少不必要的重仿真，提升整体效率。
- 最终合规兜底：保存前强制修补，避免输出不合规导致零分。

## 常用参数
- `--case / --all-cases` 二选一（单例或批量）
- `--iterations N` 增大更充分（更慢）；建议 1000~3000
- `--no-hotspot` 关闭热仿真，仅用代理（调参快）
（脚本已内置：`--out /home/yi/chip/output --simulated-annealing`）

## 成果查看
- 线长：`output/CaseX/CaseX.positions` 对应网络文件计算 HPWL
- 温度：`output/CaseX/*_temp.steady` 内的最大值为峰温
- 日志：`output/run.log`

## 致谢与参考
- HotSpot 热仿真框架
- TAP-2.5D 思路（跳跃邻域、占用网格、自适应接受）

—— 若高温案例 2000 次后仍温度不降：可再加一轮预分散、把高温阶段热权重下限提高到 ≥0.8，并提高跳跃邻域频率。
# chip3
