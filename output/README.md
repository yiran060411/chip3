# 输出文件夹结构说明

## 📁 文件夹组织

所有输出文件都统一保存在 `output/` 文件夹中，按测试用例分组织。

```
output/
├── Case1/          # 测试用例1的结果
├── Case2/          # 测试用例2的结果
├── Case3/          # 测试用例3的结果
├── Case4/          # 测试用例4的结果
├── Case5/          # 测试用例5的结果
├── Case6/          # 测试用例6的结果
├── Case7/          # 测试用例7的结果
├── Case8/          # 测试用例8的结果
├── Case9/          # 测试用例9的结果
├── Case10/         # 测试用例10的结果
└── README.md       # 本说明文件
```

## 📄 每个测试用例文件夹内容

每个 `CaseX/` 文件夹包含以下文件：

### 🎯 主要结果文件
- **`CaseX.positions`**: 最终布局结果文件（赛题要求的输出格式）
  - 包含每个芯粒的位置、旋转角度、翻转状态
  - 格式：`芯粒名 形状 顶点数 (x1,y1) (x2,y2) (x3,y3) (x4,y4)`

### 🔥 HotSpot热仿真文件
- **`CaseX_temp.flp`**: 布局文件（Floorplan）
  - 描述每个芯粒的几何形状和位置
  - 用于HotSpot热仿真输入

- **`CaseX_temp.ptrace`**: 功耗文件（Power Trace）
  - 包含每个芯粒的功耗信息
  - 用于HotSpot热仿真输入

- **`CaseX_temp.steady`**: 温度结果文件
  - HotSpot热仿真的输出结果
  - 包含每个芯粒的稳态温度

### ⚙️ 配置文件
- **`hotspot.config`**: HotSpot热仿真配置文件
  - 动态调整的热参数（s_spreader, s_sink, r_convec）
  - 根据系统功耗密度自动优化

- **`layers.lcf`**: 层配置文件
  - 描述3D集成电路的层结构
  - 动态更新布局文件路径

## 🚀 使用方法

### 运行单个测试用例
```bash
python3 thermal_aware_3d_optimizer.py --case ATPlace_pub/cases/Case1 --simulated-annealing --iterations 10000
```

### 运行所有测试用例
```bash
python3 thermal_aware_3d_optimizer.py --all-cases --simulated-annealing --iterations 10000
```

### 使用默认输出目录
如果不指定 `--out` 参数，所有结果将自动保存到 `output/` 文件夹。

## 📊 结果分析

### 温度分析
- 查看 `CaseX_temp.steady` 文件获取详细温度分布
- 峰值温度通常在文件末尾显示

### 布局分析
- 查看 `CaseX.positions` 文件获取最终布局
- 包含每个芯粒的精确位置和方向

### 热仿真分析
- 查看 `CaseX_temp.flp` 了解布局结构
- 查看 `CaseX_temp.ptrace` 了解功耗分布

## 🔧 文件清理

每次运行程序时，会自动清理对应测试用例文件夹中的旧文件，确保结果是最新的。

## 📈 性能指标

每个测试用例完成后，程序会输出：
- **HPWL**: 半周长线长（Half-Perimeter Wirelength）
- **热成本**: 基于峰值温度的热成本
- **峰值温度**: 系统最高温度
- **改善幅度**: 优化前后的对比

## 🎯 注意事项

1. **文件完整性**: 每个测试用例文件夹包含完整的分析结果
2. **自动清理**: 每次运行前会自动清理旧文件
3. **路径独立**: 所有文件路径都是相对路径，便于移植
4. **格式标准**: 输出文件符合赛题要求的格式标准

## 📞 技术支持

如有问题，请检查：
1. 输入文件是否正确
2. HotSpot是否正确安装
3. 输出目录是否有写入权限
4. 系统资源是否充足

---
*最后更新: 2024年9月25日*