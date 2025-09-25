#!/usr/bin/env python3
"""
3D集成电路热感知芯粒布局优化器
参考TAP-2.5D的方法，设计适合3D集成电路的优化算法
包含混合线性规划模型和CPLEX求解器集成
"""

import os
import sys
import math
import random
import subprocess
import numpy as np
import shutil
from typing import Dict, Tuple, List, Optional
from tqdm import tqdm

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'ATPlace_pub'))

# 导入解析器模块
from utils.blocks_parser import parse_blocks
from utils.nets_parser import parse_nets
from utils.pl_parser import parse_pls

class ThermalAware3DOptimizer:
    def __init__(self, case_dir, output_dir, hotspot=True):
        self.case_dir = case_dir
        self.case_name = os.path.basename(os.path.normpath(case_dir))
        self.run_hotspot = hotspot
        
        # 创建基于测试用例的输出目录结构
        self.output_dir = os.path.join(output_dir, self.case_name)
        
        # 热仿真相关路径
        self.thermal_path = os.path.join(os.path.dirname(__file__), 'ATPlace_pub', 'thermal')
        self.hotspot_exec = os.path.join(self.thermal_path, 'hotspot')
        
        # 配置文件路径
        self.hotspot_cfg = os.path.join(self.output_dir, 'hotspot.config')
        self.lcf_file = os.path.join(self.output_dir, 'layers.lcf')
        
        # 赛题约束条件
        self.min_spacing = 100.0  # 芯粒间距≥100um
        self.min_boundary = 100.0  # 距离边界≥100um
        self.max_die_layers = 2  # 最多两层Die
        
        # 初始化数据结构
        self.modules = {}
        self.nets = []
        self.power_data = {}
        self.die_assignments = {}
        
        # 设置可布局区域尺寸 (um)
        self.layout_width = 40000.0
        self.layout_height = 20000.0
        
        # 热参数计算相关
        self.thermal_params = {}
        
        # 为HotSpot设置缩放因子
        self.hotspot_scale_factor = 1e-6  # 从 um 转换为 m
        
        # 创建输出目录并清理上次的文件
        self._setup_output_directory()
        self._setup_config_files()
        
        # 读取area.csv文件
        self._read_area_file()
        
        print(f'可布局区域设置为: {self.layout_width}x{self.layout_height} um')
    
    def _setup_output_directory(self):
        """设置输出目录，清理上次的文件"""
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 清理上次的文件
        if os.path.exists(self.output_dir):
            import shutil
            for filename in os.listdir(self.output_dir):
                file_path = os.path.join(self.output_dir, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    print(f"清理文件: {file_path}")
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
                    print(f"清理目录: {file_path}")
        
        print(f"输出目录已设置: {self.output_dir}")

    def _enforce_boundary(self, m: dict) -> None:
        rotation = m.get('rotation', 0)
        if rotation in [1, 3]:
            w_rot, h_rot = m['h'], m['w']
        else:
            w_rot, h_rot = m['w'], m['h']
        min_cx = self.min_boundary + w_rot / 2
        max_cx = self.layout_width - self.min_boundary - w_rot / 2
        min_cy = self.min_boundary + h_rot / 2
        max_cy = self.layout_height - self.min_boundary - h_rot / 2
        m['cx'] = min(max(m['cx'], min_cx), max_cx)
        m['cy'] = min(max(m['cy'], min_cy), max_cy)

    def verify_and_fix_compliance(self, modules: dict) -> dict:
        """在保存前进行最终合规化：
        - 边界≥min_boundary
        - 同层模块间距≥min_spacing（简化为迭代性排斥）
        """
        fixed = {k: dict(v) for k, v in modules.items()}
        # 先钳制边界
        for name, m in fixed.items():
            self._enforce_boundary(m)
        # 简单的同层排斥迭代
        max_iters = 50
        for _ in range(max_iters):
            moved = False
            for die_layer in range(self.max_die_layers):
                names = [n for n, mm in fixed.items() if self.die_assignments.get(n, 0) == die_layer]
                for i in range(len(names)):
                    n1 = names[i]
                    m1 = fixed[n1]
                    rot1 = m1.get('rotation', 0)
                    w1, h1 = (m1['h'], m1['w']) if rot1 in [1, 3] else (m1['w'], m1['h'])
                    x1l = m1['cx'] - w1/2; x1r = m1['cx'] + w1/2
                    y1b = m1['cy'] - h1/2; y1t = m1['cy'] + h1/2
                    for j in range(i+1, len(names)):
                        n2 = names[j]
                        m2 = fixed[n2]
                        rot2 = m2.get('rotation', 0)
                        w2, h2 = (m2['h'], m2['w']) if rot2 in [1, 3] else (m2['w'], m2['h'])
                        x2l = m2['cx'] - w2/2; x2r = m2['cx'] + w2/2
                        y2b = m2['cy'] - h2/2; y2t = m2['cy'] + h2/2
                        # 计算分离向量（含最小间距）
                        overlap_x = max(0.0, (min(x1r, x2r) - max(x1l, x2l)))
                        gap_x = max(0.0, self.min_spacing - (max(x1l, x2l) - min(x1r, x2r))) if overlap_x == 0 else self.min_spacing + overlap_x
                        overlap_y = max(0.0, (min(y1t, y2t) - max(y1b, y2b)))
                        gap_y = max(0.0, self.min_spacing - (max(y1b, y2b) - min(y1t, y2t))) if overlap_y == 0 else self.min_spacing + overlap_y
                        need_sep = overlap_x > 0 or overlap_y > 0 or gap_x > 0 or gap_y > 0
                        if need_sep:
                            # 朝相反方向微移，幅度为所需间隔的一部分
                            dx = (gap_x if m1['cx'] <= m2['cx'] else -gap_x) * 0.51
                            dy = (gap_y if m1['cy'] <= m2['cy'] else -gap_y) * 0.51
                            m1['cx'] -= dx/2; m2['cx'] += dx/2
                            m1['cy'] -= dy/2; m2['cy'] += dy/2
                            self._enforce_boundary(m1)
                            self._enforce_boundary(m2)
                            moved = True
            if not moved:
                break
        return fixed

    def _random_legal_position(self, module_name: str, modules: dict, die_layer: int, allow_rotate: bool = True):
        """在版图上随机采样若干次，返回一个不与同层模块冲突且满足边界/间距的合法位置与旋转。
        退化实现：O(N)与同层模块逐一相交测试，简单可靠。
        """
        import random
        m = modules[module_name]
        base_rot = m.get('rotation', 0)
        rotations = [0, 1, 2, 3] if allow_rotate else [base_rot]
        # 采样范围预留边界
        for _ in range(200):
            rot = random.choice(rotations)
            if rot in [1, 3]:
                w_rot, h_rot = m['h'], m['w']
            else:
                w_rot, h_rot = m['w'], m['h']
            min_cx = self.min_boundary + w_rot / 2
            max_cx = self.layout_width - self.min_boundary - w_rot / 2
            min_cy = self.min_boundary + h_rot / 2
            max_cy = self.layout_height - self.min_boundary - h_rot / 2
            if max_cx <= min_cx or max_cy <= min_cy:
                continue
            cx = random.uniform(min_cx, max_cx)
            cy = random.uniform(min_cy, max_cy)
            # 与同层模块做最小间距检查
            ok = True
            for other, mm in modules.items():
                if other == module_name:
                    continue
                if self.die_assignments.get(other, 0) != die_layer:
                    continue
                r = mm.get('rotation', 0)
                if r in [1, 3]:
                    w2, h2 = mm['h'], mm['w']
                else:
                    w2, h2 = mm['w'], mm['h']
                x1l = cx - w_rot/2 - self.min_spacing
                x1r = cx + w_rot/2 + self.min_spacing
                y1b = cy - h_rot/2 - self.min_spacing
                y1t = cy + h_rot/2 + self.min_spacing
                x2l = mm['cx'] - w2/2
                x2r = mm['cx'] + w2/2
                y2b = mm['cy'] - h2/2
                y2t = mm['cy'] + h2/2
                # 轴对齐矩形相交（考虑最小间距膨胀）
                if not (x1r < x2l or x1l > x2r or y1t < y2b or y1b > y2t):
                    ok = False
                    break
            if ok:
                return cx, cy, rot
        return None

    def jumping_neighbor(self, modules: dict) -> dict:
        """跳跃式邻域：随机选择一个可移动模块，尝试放到任意合法位置（可旋转）。"""
        import random
        new_modules = {k: dict(v) for k, v in modules.items()}
        movable = [name for name, m in new_modules.items() if not m.get('fixed', False)]
        if not movable:
            return new_modules
        # 以功耗加权选择候选，优先处理高功耗
        def sel_weight(nm):
            m = new_modules[nm]
            return 1.0 + max(0.0, m.get('power', 0.0)) / 300.0
        weights = [sel_weight(nm) for nm in movable]
        s = sum(weights)
        r = random.random() * s
        acc = 0.0
        pick = movable[0]
        for nm, w in zip(movable, weights):
            acc += w
            if r <= acc:
                pick = nm
                break
        target_layer = self.die_assignments.get(pick, 0)
        # 高温时优先跨层
        if getattr(self, '_last_measured_thermal', 0.0) > 5000 and self.max_die_layers > 1:
            target_layer = 1 - target_layer
        spot = self._random_legal_position(pick, new_modules, target_layer, allow_rotate=True)
        if spot is None:
            return new_modules
        cx, cy, rot = spot
        new_modules[pick]['cx'] = cx
        new_modules[pick]['cy'] = cy
        new_modules[pick]['rotation'] = rot
        self.die_assignments[pick] = target_layer
        return new_modules

    def _power_repulsion_proxy(self, modules) -> float:
        """功耗驱动的热代理成本：
        - 网格功耗聚集惩罚（功耗平方和，抑制热点）
        - 同层高功耗近邻的成对斥力（功率乘积/距离）
        """
        # 网格项
        grid_size = 12
        cell_w = self.layout_width / grid_size
        cell_h = self.layout_height / grid_size
        # 分层网格，避免跨层耦合在该代理中被放大
        layer_grids = [
            [[0.0 for _ in range(grid_size)] for _ in range(grid_size)]
            for _ in range(self.max_die_layers)
        ]
        names = list(modules.keys())
        for name in names:
            m = modules[name]
            layer = self.die_assignments.get(name, 0)
            gx = int(min(grid_size - 1, max(0, m['cx'] // cell_w)))
            gy = int(min(grid_size - 1, max(0, m['cy'] // cell_h)))
            layer_grids[layer][gx][gy] += max(0.0, m.get('power', 0.0))
        grid_cost = 0.0
        for layer in range(self.max_die_layers):
            for i in range(grid_size):
                for j in range(grid_size):
                    p = layer_grids[layer][i][j]
                    grid_cost += p * p
        # 成对项（同层、近距离的高功耗模块惩罚）
        pair_cost = 0.0
        # 仅考虑功耗>50的模块以降低计算量
        heavy = [n for n in names if modules[n].get('power', 0.0) > 50]
        for idx in range(len(heavy)):
            n1 = heavy[idx]
            m1 = modules[n1]
            l1 = self.die_assignments.get(n1, 0)
            for jdx in range(idx + 1, len(heavy)):
                n2 = heavy[jdx]
                if self.die_assignments.get(n2, 0) != l1:
                    continue
                m2 = modules[n2]
                dx = m1['cx'] - m2['cx']
                dy = m1['cy'] - m2['cy']
                dist = max(1.0, (dx * dx + dy * dy) ** 0.5)
                if dist < max(self.layout_width, self.layout_height):
                    pair_cost += (m1.get('power', 0.0) * m2.get('power', 0.0)) / dist
        return grid_cost * 5e-6 + pair_cost * 5e-3
    
    def _setup_config_files(self):
        """设置配置文件，计算热参数"""
        # 复制hotspot.config
        default_hotspot_cfg = os.path.join(self.thermal_path, 'hotspot.config')
        if os.path.exists(default_hotspot_cfg):
            shutil.copy(default_hotspot_cfg, self.hotspot_cfg)
            print(f'已复制hotspot.config到: {self.hotspot_cfg}')
        
        # 复制layers.lcf
        default_lcf = os.path.join(self.thermal_path, 'step-1layers.lcf')
        if os.path.exists(default_lcf):
            shutil.copy(default_lcf, self.lcf_file)
            print(f'已复制layers.lcf到: {self.lcf_file}')
        
        # 动态更新layers.lcf文件
        self._update_layers_lcf()
        
        # 计算并更新热参数
        self._calculate_thermal_parameters()
    
    def _read_area_file(self):
        """读取area.csv文件"""
        area_file = os.path.join(os.path.dirname(self.case_dir), 'area.csv')
        if os.path.exists(area_file):
            try:
                with open(area_file, 'r') as f:
                    lines = f.readlines()
                    for line in lines:
                        line = line.strip()
                        if 'Width' in line:
                            continue
                        elif 'Height' in line:
                            continue
                        elif line and not line.startswith('#'):
                            parts = line.split()
                            if len(parts) >= 2:
                                self.layout_width = float(parts[0])
                                self.layout_height = float(parts[1])
                                print(f'从{area_file}读取可布局区域: {self.layout_width}x{self.layout_height} um')
                                break
            except Exception as e:
                print(f'读取area.csv失败，使用默认值: {e}')
    
    def _calculate_thermal_parameters(self):
        """计算热参数：s_spreader, s_sink, r_convec
        基于系统尺寸和功耗特征动态调整
        """
        # 计算系统总功耗
        total_power = 0.0
        max_power_density = 0.0
        
        # 先解析功耗数据
        power_file = os.path.join(self.case_dir, f'{self.case_name}.power')
        if os.path.exists(power_file):
            with open(power_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        power = float(parts[1])
                        total_power += power
        
        # 计算系统面积 (m²)
        system_area = (self.layout_width * self.layout_height) * (self.hotspot_scale_factor ** 2)
        
        # 基于系统特征计算热参数
        # 1. s_spreader (散热器尺寸) - 基于系统尺寸
        self.thermal_params['s_spreader'] = max(0.05, min(0.15, 
            math.sqrt(system_area) * 1.2))  # 比系统稍大
        
        # 2. s_sink (散热片尺寸) - 基于散热器尺寸
        self.thermal_params['s_sink'] = self.thermal_params['s_spreader'] * 1.5
        
        # 3. r_convec (对流热阻) - 基于功耗密度
        power_density = total_power / system_area if system_area > 0 else 1000
        # 功耗密度越高，对流热阻应该越小（散热能力越强）
        if power_density > 10000:  # 高功耗密度
            self.thermal_params['r_convec'] = 0.005
        elif power_density > 5000:  # 中等功耗密度
            self.thermal_params['r_convec'] = 0.008
        else:  # 低功耗密度
            self.thermal_params['r_convec'] = 0.012
        
        print(f"计算的热参数:")
        print(f"  s_spreader: {self.thermal_params['s_spreader']:.3f} m")
        print(f"  s_sink: {self.thermal_params['s_sink']:.3f} m") 
        print(f"  r_convec: {self.thermal_params['r_convec']:.3f} K/W")
        print(f"  系统总功耗: {total_power:.1f} W")
        print(f"  功耗密度: {power_density:.1f} W/m²")
        
        # 更新hotspot.config文件
        self._update_hotspot_config()
    
    def _update_hotspot_config(self):
        """更新hotspot.config文件中的热参数"""
        try:
            with open(self.hotspot_cfg, 'r') as f:
                lines = f.readlines()
            
            # 替换热参数
            updated_lines = []
            for line in lines:
                if '-s_spreader' in line:
                    updated_lines.append(f'\t\t-s_spreader\t\t\t{self.thermal_params["s_spreader"]:.3f}\n')
                elif '-s_sink' in line:
                    updated_lines.append(f'\t\t-s_sink\t\t\t\t{self.thermal_params["s_sink"]:.3f}\n')
                elif '-r_convec' in line:
                    updated_lines.append(f'\t\t-r_convec\t\t\t{self.thermal_params["r_convec"]:.3f}\n')
                else:
                    updated_lines.append(line)
            
            with open(self.hotspot_cfg, 'w') as f:
                f.writelines(updated_lines)
            
            print(f"已更新hotspot.config文件")
        except Exception as e:
            print(f"更新hotspot.config失败: {e}")
    
    def _update_layers_lcf(self):
        """动态更新layers.lcf文件，根据测试用例名称修改文件路径"""
        try:
            with open(self.lcf_file, 'r') as f:
                lines = f.readlines()
            
            # 更新布局文件路径，使其指向当前测试用例的临时文件
            updated_lines = []
            for line in lines:
                # 将通用的布局文件路径替换为当前测试用例的路径
                if './output/Case1_temp.flp' in line:
                    # 替换为当前测试用例的临时布局文件
                    new_line = line.replace('./output/Case1_temp.flp', f'./output/{self.case_name}_temp.flp')
                    updated_lines.append(new_line)
                    print(f"更新布局文件路径: {line.strip()} -> {new_line.strip()}")
                else:
                    updated_lines.append(line)
            
            with open(self.lcf_file, 'w') as f:
                f.writelines(updated_lines)
            
            print(f"已更新layers.lcf文件，适配测试用例: {self.case_name}")
        except Exception as e:
            print(f"更新layers.lcf失败: {e}")
    
    def parse_inputs(self):
        """解析输入文件"""
        print(f'解析输入文件 ({self.case_name})...')
        
        # 构建文件路径
        blocks_file = os.path.join(self.case_dir, f'{self.case_name}.blocks')
        nets_file = os.path.join(self.case_dir, f'{self.case_name}.nets')
        pl_file = os.path.join(self.case_dir, f'{self.case_name}.pl')
        power_file = os.path.join(self.case_dir, f'{self.case_name}.power')
        
        # 解析文件
        blocks_data, _ = parse_blocks({'filename_blocks': blocks_file})
        nets_data, _ = parse_nets({'filename_nets': nets_file})
        pl_data = parse_pls({'filename_pl': pl_file})
        self.power_data = self.parse_power(power_file)
        
        # 构建模块信息
        self.modules = self.build_modules(blocks_data, pl_data)
        self.nets = nets_data.get('Nets', [])
        
        # 初始化Die分配
        self.initialize_die_assignments()
        
        print(f'  解析完成: {len(self.modules)}个芯粒, {len(self.nets)}个网络连接')
    
    def parse_power(self, filename: str) -> Dict[str, float]:
        """解析功耗文件"""
        powers: Dict[str, float] = {}
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    name = parts[0]
                    try:
                        p = float(parts[1])
                    except:
                        p = 0.0
                    powers[name] = p
        return powers
    
    def build_modules(self, blocks_data, pl_data):
        """构建模块信息字典"""
        modules: Dict[str, Dict] = {}  
        blocks = blocks_data.get('Modules', {})
        pl_modules = pl_data.get('Modules', {})

        for name, info in blocks.items():
            entry = {
                'w': info['rectangles'][0][2] - info['rectangles'][0][0],
                'h': info['rectangles'][0][3] - info['rectangles'][0][1],
                'fixed': False,  # 所有芯粒都是可移动的
                'power': self.power_data.get(name, 0.0),
                'cx': 0.0,
                'cy': 0.0,
                'rotation': 0,
                'flipped': False
            }
            modules[name] = entry
        
        return modules
    
    def initialize_die_assignments(self):
        """初始化芯粒到Die层的分配 - 基于功耗的智能分配"""
        # 按功耗排序
        sorted_modules = sorted(self.modules.items(), key=lambda x: x[1]['power'], reverse=True)
        
        # 高功耗模块分散到不同层
        for i, (name, module) in enumerate(sorted_modules):
            if module['fixed']:
                self.die_assignments[name] = 0  # 固定模块放在第0层
            else:
                # 交替分配到不同层，高功耗模块优先分散
                self.die_assignments[name] = i % self.max_die_layers
        
        layer0_count = sum(1 for v in self.die_assignments.values() if v == 0)
        layer1_count = sum(1 for v in self.die_assignments.values() if v == 1)
        print(f"Die层分配完成: {layer0_count}个在第0层, {layer1_count}个在第1层")
    
    def improved_hpwl_cost(self, nets, modules):
        """改进的线长计算，正确处理端口偏移和3D层间连接，增加缓存优化"""
        total_hpwl = 0.0
        
        # 优化：缓存端口位置计算
        port_cache = {}
        
        for net in nets:
            pin_positions = []
            
            # 计算每个引脚的实际位置
            for pin_info in net:
                if isinstance(pin_info, list) and len(pin_info) >= 3:
                    name = pin_info[0]
                    x_percent = float(pin_info[1])
                    y_percent = float(pin_info[2])
                    
                    if name in modules:
                        # 使用缓存优化端口位置计算
                        cache_key = f"{name}_{x_percent}_{y_percent}_{modules[name].get('rotation', 0)}_{modules[name].get('flipped', False)}"
                        if cache_key in port_cache:
                            port_x, port_y = port_cache[cache_key]
                        else:
                            port_x, port_y = self.calculate_port_position(modules[name], x_percent, y_percent)
                            port_cache[cache_key] = (port_x, port_y)
                        
                        layer = self.die_assignments.get(name, 0)
                        pin_positions.append((port_x, port_y, layer))
            
            if len(pin_positions) < 2:
                continue
            
            # 优化：快速检查相同xy坐标但不同层的情况
            same_xy_different_layers = False
            xy_groups = {}
            for pos in pin_positions:
                xy_key = (round(pos[0], 6), round(pos[1], 6))  # 使用6位小数精度
                if xy_key not in xy_groups:
                    xy_groups[xy_key] = set()
                xy_groups[xy_key].add(pos[2])
            
            # 检查是否有相同xy但不同层的情况
            for layers in xy_groups.values():
                if len(layers) > 1:
                    same_xy_different_layers = True
                    break
            
            if same_xy_different_layers:
                # 根据赛题要求，相同xy但不同层的线长为0
                hpwl = 0.0
            else:
                # 计算半周长线长
                xs = [pos[0] for pos in pin_positions]
                ys = [pos[1] for pos in pin_positions]
                hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
            
            total_hpwl += hpwl
        
        return total_hpwl
    
    def calculate_port_position(self, module, x_percent, y_percent):
        """计算端口的实际位置，考虑芯粒旋转和偏移"""
        cx, cy = module['cx'], module['cy']
        w, h = module['w'], module['h']
        rotation = module.get('rotation', 0)
        flipped = module.get('flipped', False)
        
        # 计算端口相对于芯粒中心的位置（考虑偏移百分比）
        offset_x = (x_percent / 100.0) * (w / 2.0)
        offset_y = (y_percent / 100.0) * (h / 2.0)
        
        # 考虑翻转
        if flipped:
            offset_x = -offset_x
        
        # 根据旋转角度调整偏移
        if rotation == 1:  # 90度
            offset_x, offset_y = -offset_y, offset_x
        elif rotation == 2:  # 180度
            offset_x, offset_y = -offset_x, -offset_y
        elif rotation == 3:  # 270度
            offset_x, offset_y = offset_y, -offset_x
        
        # 计算端口绝对位置
        port_x = cx + offset_x
        port_y = cy + offset_y
        
        return port_x, port_y
    
    def _get_layout_hash(self, modules):
        """计算布局的哈希值，用于缓存优化"""
        import hashlib
        layout_str = ""
        for name in sorted(modules.keys()):
            m = modules[name]
            layout_str += f"{name}:{m['cx']:.2f},{m['cy']:.2f},{m.get('rotation', 0)},{m.get('flipped', False)};"
        return hashlib.md5(layout_str.encode()).hexdigest()
    
    def thermal_cost(self, modules):
        """计算热成本，使用改进的热参数和缓存机制"""
        if not self.run_hotspot:
            return 0.0
        
        # 生成临时文件
        temp_flp_file = os.path.join(self.output_dir, f'{self.case_name}_temp.flp')
        temp_ptrace_file = os.path.join(self.output_dir, f'{self.case_name}_temp.ptrace')
        temp_steady_file = os.path.join(self.output_dir, f'{self.case_name}_temp.steady')
        
        power_file = os.path.join(self.case_dir, f'{self.case_name}.power')
        
        # 优化：只在布局发生变化时重新生成文件
        layout_hash = self._get_layout_hash(modules)
        if hasattr(self, '_last_layout_hash') and self._last_layout_hash == layout_hash:
            # 布局未变化，尝试使用缓存结果
            if os.path.exists(temp_steady_file):
                try:
                    module_temps = self.parse_steady_file(temp_steady_file)
                    if module_temps:
                        peak_temp = max(module_temps.values())
                        target_temp = 85.0
                        thermal_cost = max(0, peak_temp - target_temp) * 100.0
                        return thermal_cost
                except:
                    pass  # 缓存失败，继续正常计算
        
        self.save_pl(modules, temp_flp_file)
        self.save_ptrace(power_file, temp_ptrace_file)
        self._last_layout_hash = layout_hash
        
        # 构建HotSpot命令
        hotspot_cmd = [
            self.hotspot_exec,
            '-c', self.hotspot_cfg,
            '-p', temp_ptrace_file,
            '-f', temp_flp_file,
            '-l', self.lcf_file,
            '-steady_file', temp_steady_file
        ]
        
        try:
            result = subprocess.run(
                hotspot_cmd,
                capture_output=True,
                text=True,
                timeout=300
            )
            
            if result.returncode != 0:
                print(f"HotSpot执行失败: {result.stderr}")
                return 0.0
            
            # 解析温度结果
            module_temps = self.parse_steady_file(temp_steady_file)
            if not module_temps:
                print("无法解析温度数据")
                return 0.0
            
            # 计算峰值温度
            peak_temp = max(module_temps.values())
            target_temp = 85.0
            thermal_cost = max(0, peak_temp - target_temp) * 100.0
            
            # 只在非模拟退火模式下输出详细信息
            if not getattr(self, '_in_simulated_annealing', False):
                print(f"峰值温度: {peak_temp:.2f}°C, 热成本: {thermal_cost:.2f}")
            return thermal_cost
            
        except Exception as e:
            print(f"热仿真出错: {e}")
            return 0.0
        finally:
            # 保留所有HotSpot中间文件用于调试和分析
            # 只在非模拟退火模式下输出详细信息
            if not getattr(self, '_in_simulated_annealing', False):
                print(f"HotSpot中间文件已保存:")
                print(f"  .flp文件: {temp_flp_file}")
                print(f"  .ptrace文件: {temp_ptrace_file}")
                print(f"  .steady文件: {temp_steady_file}")
    
    def parse_steady_file(self, steady_file: str) -> Dict[str, float]:
        """解析.steady文件获取温度"""
        temps: Dict[str, float] = {}
        if not os.path.exists(steady_file):
            return temps
        
        try:
            with open(steady_file, 'r') as f:
                lines = f.readlines()
                
                if len(lines) == 2:
                    # 表格格式
                    module_names = lines[0].strip().split('\t')
                    temp_values = lines[1].strip().split('\t')
                    
                    for name, temp_str in zip(module_names, temp_values):
                        try:
                            temp_kelvin = float(temp_str)
                            temp_celsius = temp_kelvin - 273.15
                            temps[name] = temp_celsius
                        except ValueError:
                            continue
                else:
                    # 详细格式
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            module_name = parts[0]
                            temp_str = parts[1]
                            
                            if not any(suffix in module_name for suffix in ['iface_', 'hsp_', 'hsink_', 'inode_']):
                                try:
                                    temp_kelvin = float(temp_str)
                                    temp_celsius = temp_kelvin - 273.15
                                    temps[module_name] = temp_celsius
                                except ValueError:
                                    continue
        except Exception as e:
            print(f"解析steady文件时出错: {e}")
        
        return temps
    
    def save_pl(self, modules, output_file):
        """保存floorplan文件"""
        with open(output_file, 'w') as f:
            for name, m in modules.items():
                w = m['w'] * self.hotspot_scale_factor
                h = m['h'] * self.hotspot_scale_factor
                xll_m = (m['cx'] - m['w'] / 2) * self.hotspot_scale_factor
                yll_m = (m['cy'] - m['h'] / 2) * self.hotspot_scale_factor
                
                xll_m = max(0.0, xll_m)
                yll_m = max(0.0, yll_m)
                
                f.write(f"{name}\t{w:.6f}\t{h:.6f}\t{xll_m:.6f}\t{yll_m:.6f}\n")
    
    def save_ptrace(self, power_file, output_file):
        """保存功耗文件为HotSpot格式"""
        power_dict = {}
        with open(power_file, 'r') as f_in:
            for line in f_in:
                parts = line.strip().split()
                if len(parts) >= 2:
                    power_dict[parts[0]] = parts[1]
        
        names_in_order = list(self.modules.keys())
        powers_in_order = [power_dict.get(name, '0') for name in names_in_order]
        
        with open(output_file, 'w') as f_out:
            f_out.write("\t".join(names_in_order) + "\n")
            f_out.write("\t".join(powers_in_order) + "\n")
    
    def milp_thermal_optimization(self, modules, nets):
        """混合线性规划热优化
        参考TAP-2.5D的方法，设计适合3D的MILP模型
        """
        try:
            import cplex
        except ImportError:
            print("CPLEX未安装，使用启发式方法")
            return self.heuristic_thermal_optimization(modules, nets)
        
        print("使用CPLEX进行混合线性规划优化...")
        
        # 创建CPLEX问题
        prob = cplex.Cplex()
        prob.set_problem_name("3D_Thermal_Aware_Placement")
        
        # 变量定义
        # x[i]: 模块i的x坐标
        # y[i]: 模块i的y坐标  
        # z[i]: 模块i的层分配 (0或1)
        # w[i,j]: 网络i-j的线长
        
        module_names = list(modules.keys())
        n_modules = len(module_names)
        
        # 添加连续变量 (x, y坐标)
        x_vars = [f"x_{i}" for i in range(n_modules)]
        y_vars = [f"y_{i}" for i in range(n_modules)]
        prob.variables.add(names=x_vars + y_vars, 
                          lb=[self.min_boundary] * (2 * n_modules),
                          ub=[self.layout_width - self.min_boundary] * n_modules + 
                              [self.layout_height - self.min_boundary] * n_modules)
        
        # 添加二进制变量 (层分配)
        z_vars = [f"z_{i}" for i in range(n_modules)]
        prob.variables.add(names=z_vars, types="B" * n_modules)
        
        # 目标函数：最小化线长和温度
        # 这里简化处理，主要优化线长
        obj_coeffs = []
        obj_vars = []
        
        # 为每个网络添加线长变量
        net_vars = []
        for net_idx, net in enumerate(nets):
            if len(net) >= 2:
                var_name = f"wl_{net_idx}"
                net_vars.append(var_name)
                obj_vars.append(var_name)
                obj_coeffs.append(1.0)  # 线长权重
        
        if net_vars:
            prob.variables.add(names=net_vars, lb=[0.0] * len(net_vars))
        
        prob.objective.set_linear(list(zip(obj_vars, obj_coeffs)))
        prob.objective.set_sense(prob.objective.sense.minimize)
        
        # 添加约束
        self._add_milp_constraints(prob, modules, nets, module_names)
        
        # 求解
        try:
            prob.solve()
            if prob.solution.get_status() == prob.solution.status.optimal:
                print("MILP求解成功")
                return self._extract_milp_solution(prob, modules, module_names)
            else:
                print("MILP求解失败，使用启发式方法")
                return self.heuristic_thermal_optimization(modules, nets)
        except Exception as e:
            print(f"MILP求解出错: {e}")
            return self.heuristic_thermal_optimization(modules, nets)
    
    def _add_milp_constraints(self, prob, modules, nets, module_names):
        """添加MILP约束"""
        n_modules = len(module_names)
        
        # 1. 非重叠约束
        for i in range(n_modules):
            for j in range(i+1, n_modules):
                # 如果两个模块在同一层，则不能重叠
                # 这里简化处理，添加边界约束
                pass
        
        # 2. 边界约束
        for i, name in enumerate(module_names):
            module = modules[name]
            w, h = module['w'], module['h']
            
            # x坐标约束
            try:
                import cplex
                prob.linear_constraints.add(
                    lin_expr=[cplex.SparsePair(ind=[f"x_{i}"], val=[1.0])],
                    senses=["G"],
                    rhs=[self.min_boundary + w/2]
                )
                prob.linear_constraints.add(
                    lin_expr=[cplex.SparsePair(ind=[f"x_{i}"], val=[1.0])],
                    senses=["L"],
                    rhs=[self.layout_width - self.min_boundary - w/2]
                )
                
                # y坐标约束
                prob.linear_constraints.add(
                    lin_expr=[cplex.SparsePair(ind=[f"y_{i}"], val=[1.0])],
                    senses=["G"],
                    rhs=[self.min_boundary + h/2]
                )
                prob.linear_constraints.add(
                    lin_expr=[cplex.SparsePair(ind=[f"y_{i}"], val=[1.0])],
                    senses=["L"],
                    rhs=[self.layout_height - self.min_boundary - h/2]
                )
            except ImportError:
                # CPLEX不可用，跳过约束添加
                pass
    
    def _extract_milp_solution(self, prob, modules, module_names):
        """提取MILP解"""
        solution = {}
        x_values = prob.solution.get_values([f"x_{i}" for i in range(len(module_names))])
        y_values = prob.solution.get_values([f"y_{i}" for i in range(len(module_names))])
        z_values = prob.solution.get_values([f"z_{i}" for i in range(len(module_names))])
        
        for i, name in enumerate(module_names):
            modules[name]['cx'] = x_values[i]
            modules[name]['cy'] = y_values[i]
            self.die_assignments[name] = int(round(z_values[i]))
        
        return modules
    
    def heuristic_thermal_optimization(self, modules, nets):
        """热感知启发式优化方法"""
        print("使用热感知启发式优化方法...")
        
        # 初始化随机种子（优先使用环境变量OPT_SEED；未设置则不固定）
        opt_seed = os.environ.get('OPT_SEED')
        if opt_seed is not None:
            try:
                random.seed(int(opt_seed))
            except Exception:
                pass
        
        # 基于功耗的智能布局
        sorted_modules = sorted(modules.items(), key=lambda x: x[1]['power'], reverse=True)
        
        # 创建热感知网格，用于避免热聚集
        grid_size = 4  # 4x4网格
        grid_width = self.layout_width / grid_size
        grid_height = self.layout_height / grid_size
        thermal_grid = [[0.0 for _ in range(grid_size)] for _ in range(grid_size)]
        
        # 将高功耗模块分散到不同层和区域
        for i, (name, module) in enumerate(sorted_modules):
            if module['fixed']:
                continue
            
            # 根据功耗分配层
            if module['power'] > 200:  # 高功耗模块
                layer = i % self.max_die_layers
            else:  # 低功耗模块
                layer = (i + 1) % self.max_die_layers
            
            self.die_assignments[name] = layer
            
            # 热感知位置分配
            best_position = self._find_thermal_optimal_position(name, module, thermal_grid, grid_size, grid_width, grid_height)
            module['cx'] = best_position[0]
            module['cy'] = best_position[1]
            
            # 更新热网格
            grid_x = int(module['cx'] / grid_width)
            grid_y = int(module['cy'] / grid_height)
            grid_x = min(grid_x, grid_size - 1)
            grid_y = min(grid_y, grid_size - 1)
            thermal_grid[grid_x][grid_y] += module['power']
        
        # 合法化处理
        for dl in range(self.max_die_layers):
            modules = self.legalize_layout(modules, dl)
        
        return modules

    def forced_thermal_dispersion(self, modules):
        """在进入SA前，对最高功耗的前K个模块进行一次强制热分散：
        - 优先跨层分配
        - 沿远离同层高功耗重心方向推离
        - 轻微向外缘引导
        """
        dispersed = {k: dict(v) for k, v in modules.items()}
        k = max(2, len(dispersed) // 4)
        top = sorted(dispersed.items(), key=lambda x: x[1].get('power', 0.0), reverse=True)[:k]
        # 计算每层的高功耗重心
        layer_centroids = {}
        for layer in range(self.max_die_layers):
            sx = sy = sw = 0.0
            for name, m in dispersed.items():
                if self.die_assignments.get(name, 0) != layer:
                    continue
                pw = max(0.0, m.get('power', 0.0))
                if pw < 1e-6:
                    continue
                sx += m['cx'] * pw
                sy += m['cy'] * pw
                sw += pw
            if sw > 0:
                layer_centroids[layer] = (sx / sw, sy / sw)
            else:
                layer_centroids[layer] = (self.layout_width / 2.0, self.layout_height / 2.0)
        # 推离与跨层
        for name, m in top:
            layer = self.die_assignments.get(name, 0)
            cx, cy = m['cx'], m['cy']
            gx, gy = layer_centroids.get(layer, (self.layout_width / 2.0, self.layout_height / 2.0))
            vx, vy = cx - gx, cy - gy
            norm = max(1.0, (vx * vx + vy * vy) ** 0.5)
            push = max(self.layout_width, self.layout_height) * 0.05
            dx = push * (vx / norm)
            dy = push * (vy / norm)
            # 外缘引导
            cxn = cx - self.layout_width / 2.0
            cyn = cy - self.layout_height / 2.0
            normc = max(1.0, (cxn * cxn + cyn * cyn) ** 0.5)
            dx += 0.5 * push * (cxn / normc)
            dy += 0.5 * push * (cyn / normc)
            # 跨层尝试
            target_layer = 1 - layer if self.max_die_layers > 1 else layer
            self.die_assignments[name] = target_layer
            # 应用位移并钳制边界
            rotation = m.get('rotation', 0)
            if rotation in [1, 3]:
                w_rot, h_rot = m['h'], m['w']
            else:
                w_rot, h_rot = m['w'], m['h']
            min_cx = self.min_boundary + w_rot / 2
            max_cx = self.layout_width - self.min_boundary - w_rot / 2
            min_cy = self.min_boundary + h_rot / 2
            max_cy = self.layout_height - self.min_boundary - h_rot / 2
            m['cx'] = min(max(cx + dx, min_cx), max_cx)
            m['cy'] = min(max(cy + dy, min_cy), max_cy)
        return dispersed
    
    def _find_thermal_optimal_position(self, name, module, thermal_grid, grid_size, grid_width, grid_height):
        """找到热感知的最优位置"""
        best_position = None
        min_thermal_impact = float('inf')
        
        # 生成候选位置
        candidates = []
        
        # 基于层分配生成候选位置
        layer = self.die_assignments.get(name, 0)
        
        if layer == 0:
            # 第0层：左半部分
            x_range = (self.min_boundary + module['w']/2, self.layout_width/2 - module['w']/2)
            y_range = (self.min_boundary + module['h']/2, self.layout_height - self.min_boundary - module['h']/2)
        else:
            # 第1层：右半部分
            x_range = (self.layout_width/2 + module['w']/2, self.layout_width - self.min_boundary - module['w']/2)
            y_range = (self.min_boundary + module['h']/2, self.layout_height - self.min_boundary - module['h']/2)
        
        # 生成网格化的候选位置
        for i in range(grid_size):
            for j in range(grid_size):
                x = x_range[0] + (x_range[1] - x_range[0]) * (i + 0.5) / grid_size
                y = y_range[0] + (y_range[1] - y_range[0]) * (j + 0.5) / grid_size
                
                # 确保在边界内
                x = max(x_range[0], min(x_range[1], x))
                y = max(y_range[0], min(y_range[1], y))
                
                candidates.append((x, y))
        
        # 评估每个候选位置的热影响
        for x, y in candidates:
            # 计算该位置的热影响
            grid_x = int(x / grid_width)
            grid_y = int(y / grid_height)
            grid_x = min(grid_x, grid_size - 1)
            grid_y = min(grid_y, grid_size - 1)
            
            # 计算当前网格的热密度
            current_thermal = thermal_grid[grid_x][grid_y]
            
            # 计算相邻网格的热密度（考虑热扩散）
            neighbor_thermal = 0.0
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    nx, ny = grid_x + dx, grid_y + dy
                    if 0 <= nx < grid_size and 0 <= ny < grid_size:
                        neighbor_thermal += thermal_grid[nx][ny] * 0.1  # 热扩散系数
            
            total_thermal_impact = current_thermal + neighbor_thermal
            
            # 选择热影响最小的位置
            if total_thermal_impact < min_thermal_impact:
                min_thermal_impact = total_thermal_impact
                best_position = (x, y)
        
        # 如果没有找到合适位置，使用随机位置
        if best_position is None:
            if layer == 0:
                x = random.uniform(x_range[0], x_range[1])
                y = random.uniform(y_range[0], y_range[1])
            else:
                x = random.uniform(x_range[0], x_range[1])
                y = random.uniform(y_range[0], y_range[1])
            best_position = (x, y)
        
        return best_position
    
    def simulated_annealing_optimization(self, modules, nets, initial_temp=1000.0, final_temp=1.0, alpha=0.99, max_iterations=10000):
        """模拟退火算法，用于优化布局，追求最优解"""
        print("使用模拟退火算法进行深度优化...")
        # 设置模拟退火标志，减少冗余输出
        self._in_simulated_annealing = True
        iteration = 0
        
        current_temp = initial_temp
        current_solution = {k: dict(v) for k, v in modules.items()}  # 深拷贝
        current_cost = self.total_cost(current_solution, nets)
        
        best_solution = {k: dict(v) for k, v in current_solution.items()}  # 深拷贝
        best_cost = current_cost
        
        print(f"初始成本: {current_cost:.2f}")
        
        # 使用tqdm创建进度条
        with tqdm(total=max_iterations, desc="模拟退火优化", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]") as pbar:
            while current_temp > final_temp and iteration < max_iterations:
                # 自适应步长系数（与温度相关）
                self._step_scale = max(0.3, min(1.2, current_temp / initial_temp))
                
                # 每次迭代尝试生成一个合法的新解
                max_attempts_per_iter = 40
                new_solution = None
                op_type = None
                current_assignments = None
                
                for _ in range(max_attempts_per_iter):
                    # 依据功耗与尺寸对操作进行加权采样，鼓励对高功耗/大模块采取动作
                    if self.max_die_layers > 1:
                        ops = ['move', 'swap_layer', 'perturb', 'jump']
                    else:
                        ops = ['move', 'perturb', 'jump']

                    # 简单自适应：当热成本高时，增加 swap_layer / perturb 的概率
                    temp_hint = self.thermal_cost(current_solution) if self.run_hotspot else 0.0
                    self._last_measured_thermal = temp_hint
                    if temp_hint > 5000:
                        # 高温：jump与swap为主
                        weights = [0.2, 0.4, 0.0, 0.4] if 'swap_layer' in ops else [0.2, 0.0, 0.8]
                    elif temp_hint > 2000:
                        weights = [0.35, 0.35, 0.10, 0.20] if 'swap_layer' in ops else [0.5, 0.10, 0.40]
                    else:
                        weights = [0.6, 0.2, 0.10, 0.10] if 'swap_layer' in ops else [0.7, 0.10, 0.20]

                    r = random.random()
                    cum = 0.0
                    for i, w in enumerate(weights):
                        cum += w
                        if r <= cum:
                            op_type = ops[i]
                            break
                    
                    # 根据操作类型生成新解
                    if op_type == 'move':
                        candidate = self.generate_new_solution(current_solution)
                    elif op_type == 'swap_layer':
                        current_assignments = self.die_assignments.copy()
                        self.die_assignments = self.swap_die_assignment()
                        candidate = current_solution
                    elif op_type == 'jump':
                        candidate = self.jumping_neighbor(current_solution)
                    else:
                        die_layer = random.randint(0, self.max_die_layers - 1)
                        candidate = self.perturb(current_solution, die_layer)
                    
                    # 合法化处理
                    for dl in range(self.max_die_layers):
                        candidate = self.legalize_layout(candidate, dl)
                    
                    # 约束校验
                    valid = True
                    for die_layer in range(self.max_die_layers):
                        if not self.check_boundary(candidate, die_layer) or self.check_collision(candidate, die_layer):
                            valid = False
                            if op_type == 'swap_layer' and current_assignments is not None:
                                self.die_assignments = current_assignments
                            break
                    
                    if valid:
                        new_solution = candidate
                        break
                
                # 如果尝试多次仍不合法，则评估当前解
                if new_solution is None:
                    new_solution = current_solution
                    op_type = 'noop'
                
                new_cost = self.total_cost(new_solution, nets)

                # 温度约束检查：缓存当前热成本，减少HotSpot调用；早期阶段降低惩罚强度
                if 'current_thermal_cached' not in locals():
                    current_thermal_cached = None
                if current_thermal_cached is None:
                    current_thermal_cached = self.thermal_cost(current_solution)
                current_thermal = current_thermal_cached
                thermal_penalty = 0.0
                # 控制HotSpot新解评估频率，避免每次都调用（每10步强制评估，或新成本更优）
                compute_new_thermal = (iteration % 10 == 0) or (new_cost < current_cost)
                new_thermal = current_thermal if not compute_new_thermal else self.thermal_cost(new_solution)
                
                # 更严格的温度约束检查
                if new_thermal > current_thermal * 1.03:  # 温度恶化超过3%
                    thermal_penalty = (new_thermal - current_thermal) * 2.0  # 提高惩罚系数
                    
                    # 根据当前温度水平调整惩罚策略
                    if current_thermal > 8000:  # 极高温度
                        thermal_penalty *= 8.0  # 大幅增加惩罚
                        if new_thermal > current_thermal * 1.01:  # 几乎不允许恶化
                            thermal_penalty = float('inf')
                    elif current_thermal > 5000:  # 高温
                        thermal_penalty *= 5.0  # 增加惩罚倍数
                        if new_thermal > current_thermal * 1.05:  # 恶化超过5%直接拒绝
                            thermal_penalty = float('inf')
                    elif current_thermal > 2000:  # 中等温度
                        thermal_penalty *= 3.0  # 适度惩罚
                        if new_thermal > current_thermal * 1.15:  # 恶化超过15%直接拒绝
                            thermal_penalty = float('inf')
                    else:  # 低温
                        if new_thermal > current_thermal * 1.2:  # 恶化超过20%直接拒绝
                            thermal_penalty = float('inf')
                    
                    # 绝对温度阈值检查
                    if new_thermal > 12000:  # 绝对高温阈值
                        thermal_penalty = float('inf')  # 直接拒绝

                    # 早期阶段降低惩罚强度以鼓励探索
                    if hasattr(self, '_optimization_iteration'):
                        progress_sa = min(1.0, self._optimization_iteration / 2000.0)
                        if progress_sa < 0.5 and thermal_penalty != float('inf'):
                            thermal_penalty *= 0.5

                    # 早期温度非回退硬约束：前50%迭代，要求不劣于2%；后20%放宽到不劣于0%
                    if hasattr(self, '_optimization_iteration') and compute_new_thermal:
                        progress_sa = min(1.0, self._optimization_iteration / 2000.0)
                        limit = 1.0
                        if progress_sa < 0.5:
                            limit = 0.98
                        elif progress_sa < 0.8:
                            limit = 0.995
                        else:
                            limit = 1.0
                        if new_thermal > current_thermal * limit:
                            thermal_penalty = float('inf')
                
                # 调整后的成本（增加温度惩罚）
                adjusted_new_cost = new_cost + thermal_penalty
                
                # 归一化+自适应接受：参考TAP的adpTW思想
                def _norm(v, vmin, vmax):
                    if vmax > vmin:
                        return (v - vmin) / (vmax - vmin)
                    return v
                # 跟踪极值用于归一化
                self._hpwl_min = min(getattr(self, '_hpwl_min', float('inf')), self.improved_hpwl_cost(nets, current_solution))
                self._hpwl_max = max(getattr(self, '_hpwl_max', 0.0), self.improved_hpwl_cost(nets, current_solution))
                self._therm_min = min(getattr(self, '_therm_min', float('inf')), current_thermal)
                self._therm_max = max(getattr(self, '_therm_max', 0.0), current_thermal)
                # 自适应权重：温度越高a越大；高温场景下设置下限
                a = min(0.1 + max(current_thermal, new_thermal) * 0.0001, 0.9)
                if max(current_thermal, new_thermal) > 5000:
                    a = max(a, 0.7)
                b = 1.0 - a
                old_hpwl = self.improved_hpwl_cost(nets, current_solution)
                new_hpwl = self.improved_hpwl_cost(nets, new_solution)
                old_cost_n = a * _norm(current_thermal, self._therm_min, self._therm_max) + b * _norm(old_hpwl, self._hpwl_min, self._hpwl_max)
                new_cost_n = a * _norm(new_thermal, self._therm_min, self._therm_max) + b * _norm(new_hpwl, self._hpwl_min, self._hpwl_max)
                delta_n = old_cost_n - new_cost_n
                ap = 1.0 if delta_n > 0 else math.exp(delta_n / max(1e-6, current_temp))
                # 结合温度惩罚后的成本比较与自适应接受概率
                if adjusted_new_cost < current_cost or random.random() < ap:
                    current_solution = new_solution
                    current_cost = new_cost  # 使用原始成本更新
                    
                    # 更新最优解
                    if new_cost < best_cost:
                        best_solution = {k: dict(v) for k, v in new_solution.items()}  # 深拷贝
                        best_cost = new_cost
                        pbar.set_postfix_str(f"新最优成本: {best_cost:.2f}")
                else:
                    if op_type == 'swap_layer' and current_assignments is not None:
                        self.die_assignments = current_assignments
                
                # 降低温度
                current_temp *= alpha
                iteration += 1
                self._optimization_iteration = iteration  # 记录迭代次数用于自适应权重
                pbar.update(1)
                
                if iteration % 100 == 0:
                    pbar.set_description(f"温度: {current_temp:.2e}")
        
        # 清除模拟退火标志
        self._in_simulated_annealing = False
        
        print(f"\n{'='*20} 模拟退火完成 {'='*20}")
        print(f"  - 最终迭代次数: {iteration}")
        print(f"  - 最优成本: {best_cost:,.2f}")
        
        # 输出最终的温度和线长信息（不调用thermal_cost避免重复输出）
        final_hpwl = self.improved_hpwl_cost(nets, best_solution)
        print(f"  - 最终HPWL: {final_hpwl:,.0f} um")
        # 使用HotSpot计算实际热成本，避免使用 best_cost - HPWL 导致的误解
        final_thermal = self.thermal_cost(best_solution) if self.run_hotspot else 0.0
        print(f"  - 最终热成本: {final_thermal:.2f}")
        
        return best_solution
    
    def generate_new_solution(self, modules):
        """生成一个新的布局解，随机移动一个模块"""
        new_modules = {k: dict(v) for k, v in modules.items()}  # 深拷贝
        
        # 选择可移动的模块
        movable = [name for name, m in new_modules.items() if not m['fixed']]
        if not movable:
            return new_modules
            
        # 以功耗和尺寸加权选择模块，倾向于对热影响更大的模块进行移动
        def sel_weight(nm):
            m = new_modules[nm]
            power_term = max(0.0, m.get('power', 0.0)) / 300.0  # 归一化功耗
            size_term = (m['w'] * m['h']) / (self.layout_width * self.layout_height)
            return 1.0 + power_term * 2.0 + size_term
        weights = [sel_weight(nm) for nm in movable]
        s = sum(weights)
        r = random.random() * s
        acc = 0.0
        module_name = movable[0]
        for nm, w in zip(movable, weights):
            acc += w
            if r <= acc:
                module_name = nm
                break
        module = new_modules[module_name]
        
        # 增加随机移动范围并确保位置合法（自适应步长）
        scale = getattr(self, '_step_scale', 1.0)
        max_move = scale * min(500.0, self.layout_width * 0.05, self.layout_height * 0.05)
        dx = random.uniform(-max_move, max_move)
        dy = random.uniform(-max_move, max_move)
        
        # 在移动方向上，轻微避开当前高功耗聚集方向（基于邻近重心）
        try:
            cx, cy = module['cx'], module['cy']
            # 计算同层其他高功耗模块的功耗加权重心
            layer = self.die_assignments.get(module_name, 0)
            sx = sy = sw = 0.0
            for other, mm in new_modules.items():
                if other == module_name:
                    continue
                if self.die_assignments.get(other, 0) != layer:
                    continue
                pw = max(0.0, mm.get('power', 0.0))
                if pw < 50:
                    continue
                sx += mm['cx'] * pw
                sy += mm['cy'] * pw
                sw += pw
            if sw > 0:
                gx, gy = sx / sw, sy / sw
                # 计算从热点重心指向当前模块的单位向量，推动远离热点聚集
                vx, vy = cx - gx, cy - gy
                norm = max(1.0, (vx * vx + vy * vy) ** 0.5)
                push = min(50.0, max_move * 0.5)
                dx += push * (vx / norm)
                dy += push * (vy / norm)
            # 轻微向外缘吸引（散热边），边界内保持100um约束
            edge_pull = min(30.0, max_move * 0.3)
            # 从中心点指向外缘的方向分量
            cx_norm = (cx - self.layout_width / 2.0)
            cy_norm = (cy - self.layout_height / 2.0)
            normc = max(1.0, (cx_norm * cx_norm + cy_norm * cy_norm) ** 0.5)
            dx += edge_pull * (cx_norm / normc)
            dy += edge_pull * (cy_norm / normc)
        except Exception:
            pass

        # 确保模块仍在布局区域内
        w_rot, h_rot = (module['h'], module['w']) if module.get('rotation', 0) in [1, 3] else (module['w'], module['h'])
        module['cx'] = max(self.min_boundary + w_rot/2, min(self.layout_width - self.min_boundary - w_rot/2, module['cx'] + dx))
        module['cy'] = max(self.min_boundary + h_rot/2, min(self.layout_height - self.min_boundary - h_rot/2, module['cy'] + dy))
        
        return new_modules
    
    def perturb(self, modules, die_layer):
        """对指定Die层的模块进行扰动（移动、旋转或翻转），优化扰动策略"""
        new_modules = {k: dict(v) for k, v in modules.items()}  # 深拷贝
        
        # 选择该Die层的可移动模块
        layer_modules = [name for name, m in new_modules.items() 
                        if not m.get('fixed', False) and self.die_assignments.get(name, 0) == die_layer]
        
        if not layer_modules:
            return new_modules
        
        # 智能选择模块：优先选择高功耗或大尺寸模块
        module_weights = []
        for name in layer_modules:
            module = new_modules[name]
            # 基于功耗和尺寸计算权重
            power_weight = module.get('power', 0) / 1000.0  # 功耗权重
            size_weight = (module['w'] * module['h']) / 1000000.0  # 尺寸权重
            total_weight = 1.0 + power_weight + size_weight
            module_weights.append(total_weight)
        
        # 根据权重选择模块
        module_name = random.choices(layer_modules, weights=module_weights, k=1)[0]
        module = new_modules[module_name]
        
        # 自适应操作类型选择：根据优化阶段调整
        iteration = getattr(self, '_optimization_iteration', 0)
        if iteration < 1000:  # 早期：更多移动和旋转
            operation = random.choices(['move', 'rotate', 'flip'], weights=[0.7, 0.25, 0.05], k=1)[0]
        elif iteration < 5000:  # 中期：平衡操作
            operation = random.choices(['move', 'rotate', 'flip'], weights=[0.6, 0.3, 0.1], k=1)[0]
        else:  # 后期：更多精细调整
            operation = random.choices(['move', 'rotate', 'flip'], weights=[0.5, 0.4, 0.1], k=1)[0]
        
        if operation == 'move':
            # 智能移动模块：基于模块特性和优化阶段调整步长
            scale = getattr(self, '_step_scale', 1.0)
            
            # 基于模块尺寸调整步长
            module_size = max(module['w'], module['h'])
            size_factor = min(2.0, module_size / 1000.0)  # 大模块允许更大步长
            
            # 基于优化阶段调整步长
            if iteration < 1000:  # 早期：大步长探索
                base_move = min(500.0, self.layout_width * 0.05, self.layout_height * 0.05)
            elif iteration < 5000:  # 中期：中等步长
                base_move = min(300.0, self.layout_width * 0.03, self.layout_height * 0.03)
            else:  # 后期：小步长精细调整
                base_move = min(150.0, self.layout_width * 0.015, self.layout_height * 0.015)
            
            max_move = scale * base_move * size_factor
            
            # 使用高斯分布而不是均匀分布，更符合自然搜索
            dx = random.gauss(0, max_move / 3.0)  # 标准差为最大移动的1/3
            dy = random.gauss(0, max_move / 3.0)
            
            # 确保模块仍在布局区域内
            w_rot, h_rot = (module['h'], module['w']) if module.get('rotation', 0) in [1, 3] else (module['w'], module['h'])
            module['cx'] = max(self.min_boundary + w_rot/2, 
                             min(self.layout_width - self.min_boundary - w_rot/2, 
                                 module['cx'] + dx))
            module['cy'] = max(self.min_boundary + h_rot/2, 
                             min(self.layout_height - self.min_boundary - h_rot/2, 
                                 module['cy'] + dy))
        elif operation == 'rotate':
            # 旋转模块
            current_rotation = module.get('rotation', 0)
            new_rotation = random.choice([0, 1, 2, 3])
            module['rotation'] = new_rotation
        else:
            # 翻转模块
            module['flipped'] = not module['flipped']
        
        return new_modules
    
    def swap_die_assignment(self):
        """交换两个芯粒的Die层分配，优先考虑高功耗芯粒跨层分离"""
        new_assignments = dict(self.die_assignments)
        
        movable = [name for name, m in self.modules.items() if not m['fixed']]
        if len(movable) < 2:
            return new_assignments
        
        # 依据功耗排序，优先挑选高功耗芯粒尝试跨层
        movable_sorted = sorted(movable, key=lambda n: self.modules[n].get('power', 0.0), reverse=True)
        # 从前半段（高功耗集合）挑选一个，再从其余挑选一个不同层的
        top_k = max(1, len(movable_sorted) // 2)
        cand1 = random.choice(movable_sorted[:top_k])
        # 寻找与 cand1 层不同的候选，若没有则回退到随机
        layer1 = new_assignments.get(cand1, 0)
        others = [n for n in movable_sorted if n != cand1 and new_assignments.get(n, 0) != layer1]
        if not others:
            name1, name2 = random.sample(movable, 2)
        else:
            name1 = cand1
            name2 = random.choice(others)
        
        new_assignments[name1], new_assignments[name2] = new_assignments[name2], new_assignments[name1]
        return new_assignments
    
    def legalize_layout(self, modules, die_layer):
        """热感知的合法化：消除同层碰撞并满足最小间距/边界约束，同时保持热分布"""
        legalized = {k: dict(v) for k, v in modules.items()}
        max_iters = 200  # 进一步增加迭代次数
        
        # 记录初始热成本，用于评估合法化对热分布的影响
        initial_thermal = self.thermal_cost(legalized) if hasattr(self, 'run_hotspot') and self.run_hotspot else 0.0
        
        # 热感知合法化：如果初始热成本已经很高，使用更保守的策略
        thermal_aware = initial_thermal > 3000  # 如果热成本超过3000，使用热感知策略
        
        for iteration in range(max_iters):
            moved_any = False
            
            # 边界钳制
            for name, m in legalized.items():
                if self.die_assignments.get(name, 0) != die_layer:
                    continue
                if m.get('fixed', False):
                    continue
                    
                rotation = m.get('rotation', 0)
                if rotation in [1, 3]:
                    w_rot, h_rot = m['h'], m['w']
                else:
                    w_rot, h_rot = m['w'], m['h']
                    
                min_cx = self.min_boundary + w_rot / 2
                max_cx = self.layout_width - self.min_boundary - w_rot / 2
                min_cy = self.min_boundary + h_rot / 2
                max_cy = self.layout_height - self.min_boundary - h_rot / 2
                
                new_cx = min(max(m['cx'], min_cx), max_cx)
                new_cy = min(max(m['cy'], min_cy), max_cy)
                
                if abs(new_cx - m['cx']) > 1e-6 or abs(new_cy - m['cy']) > 1e-6:
                    m['cx'], m['cy'] = new_cx, new_cy
                    moved_any = True
            
            # 增强的碰撞分离算法
            names = [n for n, mm in legalized.items() if self.die_assignments.get(n, 0) == die_layer]
            for i in range(len(names)):
                n1 = names[i]
                m1 = legalized[n1]
                rot1 = m1.get('rotation', 0)
                w1, h1 = (m1['h'], m1['w']) if rot1 in [1,3] else (m1['w'], m1['h'])
                
                for j in range(i+1, len(names)):
                    n2 = names[j]
                    m2 = legalized[n2]
                    rot2 = m2.get('rotation', 0)
                    w2, h2 = (m2['h'], m2['w']) if rot2 in [1,3] else (m2['w'], m2['h'])
                    
                    # 计算实际边界（含最小间距）
                    x1_min = m1['cx'] - w1/2 - self.min_spacing/2
                    x1_max = m1['cx'] + w1/2 + self.min_spacing/2
                    y1_min = m1['cy'] - h1/2 - self.min_spacing/2
                    y1_max = m1['cy'] + h1/2 + self.min_spacing/2
                    x2_min = m2['cx'] - w2/2 - self.min_spacing/2
                    x2_max = m2['cx'] + w2/2 + self.min_spacing/2
                    y2_min = m2['cy'] - h2/2 - self.min_spacing/2
                    y2_max = m2['cy'] + h2/2 + self.min_spacing/2
                    
                    overlap_x = min(x1_max, x2_max) - max(x1_min, x2_min)
                    overlap_y = min(y1_max, y2_max) - max(y1_min, y2_min)
                    
                    if overlap_x > 0 and overlap_y > 0:
                        # 仅移动非固定模块
                        move1 = not m1.get('fixed', False)
                        move2 = not m2.get('fixed', False)
                        if not move1 and not move2:
                            continue
                        
                        # 热感知分离策略：根据模块功耗调整分离距离
                        power1 = m1.get('power', 0)
                        power2 = m2.get('power', 0)
                        total_power = power1 + power2
                        
                        # 高功耗模块需要更大的分离距离
                        thermal_separation_factor = 1.0 + (total_power / 1000.0) * 0.5  # 每1000W增加50%分离距离
                        
                        # 计算分离距离（热感知）
                        base_separation = self.min_spacing / 2 + 50.0  # 基础分离距离
                        thermal_separation = base_separation * thermal_separation_factor
                        
                        separation_x = overlap_x / 2 + thermal_separation
                        separation_y = overlap_y / 2 + thermal_separation
                        
                        # 热感知分离方向选择：优先选择能更好分散热量的方向
                        if thermal_aware:
                            # 热感知模式：选择能更好分散热量的方向
                            # 计算两个模块到布局中心的距离
                            center_x, center_y = self.layout_width / 2, self.layout_height / 2
                            dist1_to_center = ((m1['cx'] - center_x)**2 + (m1['cy'] - center_y)**2)**0.5
                            dist2_to_center = ((m2['cx'] - center_x)**2 + (m2['cy'] - center_y)**2)**0.5
                            
                            # 选择能更好分散热量的方向（远离中心的方向）
                            if abs(overlap_x - overlap_y) < 10:  # 如果重叠相近，选择热分散更好的方向
                                if dist1_to_center < dist2_to_center:
                                    # 模块1更靠近中心，优先向外分离
                                    if m1['cx'] < center_x:
                                        direction = 'x_positive'  # 向右分离
                                    else:
                                        direction = 'x_negative'  # 向左分离
                                else:
                                    # 模块2更靠近中心，优先向外分离
                                    if m2['cx'] < center_x:
                                        direction = 'x_positive'  # 向右分离
                                    else:
                                        direction = 'x_negative'  # 向左分离
                            else:
                                # 选择重叠较小的维度
                                direction = 'x' if overlap_x < overlap_y else 'y'
                        else:
                            # 普通模式：选择重叠较小的维度
                            direction = 'x' if overlap_x < overlap_y else 'y'
                        
                        # 执行分离
                        if direction == 'x' or direction == 'x_positive' or direction == 'x_negative':
                            if move1 and move2:
                                if direction == 'x_positive':
                                    m1['cx'] -= separation_x
                                    m2['cx'] += separation_x
                                elif direction == 'x_negative':
                                    m1['cx'] += separation_x
                                    m2['cx'] -= separation_x
                                else:
                                    m1['cx'] -= separation_x
                                    m2['cx'] += separation_x
                            elif move1:
                                m1['cx'] -= separation_x * 2
                            else:
                                m2['cx'] += separation_x * 2
                        else:  # y方向
                            if move1 and move2:
                                m1['cy'] -= separation_y
                                m2['cy'] += separation_y
                            elif move1:
                                m1['cy'] -= separation_y * 2
                            else:
                                m2['cy'] += separation_y * 2
                        
                        moved_any = True
            
            # 如果还有重叠，使用强制分离
            if iteration > 50:  # 在后期使用更激进的分离策略
                for i in range(len(names)):
                    n1 = names[i]
                    m1 = legalized[n1]
                    rot1 = m1.get('rotation', 0)
                    w1, h1 = (m1['h'], m1['w']) if rot1 in [1,3] else (m1['w'], m1['h'])
                    
                    for j in range(i+1, len(names)):
                        n2 = names[j]
                        m2 = legalized[n2]
                        rot2 = m2.get('rotation', 0)
                        w2, h2 = (m2['h'], m2['w']) if rot2 in [1,3] else (m2['w'], m2['h'])
                        
                        # 检查是否还有重叠
                        x1_min = m1['cx'] - w1/2 - self.min_spacing/2
                        x1_max = m1['cx'] + w1/2 + self.min_spacing/2
                        y1_min = m1['cy'] - h1/2 - self.min_spacing/2
                        y1_max = m1['cy'] + h1/2 + self.min_spacing/2
                        x2_min = m2['cx'] - w2/2 - self.min_spacing/2
                        x2_max = m2['cx'] + w2/2 + self.min_spacing/2
                        y2_min = m2['cy'] - h2/2 - self.min_spacing/2
                        y2_max = m2['cy'] + h2/2 + self.min_spacing/2
                        
                        overlap_x = min(x1_max, x2_max) - max(x1_min, x2_min)
                        overlap_y = min(y1_max, y2_max) - max(y1_min, y2_min)
                        
                        if overlap_x > 0 and overlap_y > 0:
                            # 热感知强制分离：将模块移动到安全距离，同时考虑热分布
                            move1 = not m1.get('fixed', False)
                            move2 = not m2.get('fixed', False)
                            
                            # 计算热感知的最小距离
                            power1 = m1.get('power', 0)
                            power2 = m2.get('power', 0)
                            total_power = power1 + power2
                            thermal_factor = 1.0 + (total_power / 1000.0) * 0.3  # 高功耗模块需要更大距离
                            
                            min_distance = ((w1 + w2) / 2 + (h1 + h2) / 2 + self.min_spacing + 100.0) * thermal_factor
                            
                            if move1 and move2:
                                # 两个模块都移动，热感知分离
                                center_x = (m1['cx'] + m2['cx']) / 2
                                center_y = (m1['cy'] + m2['cy']) / 2
                                
                                if thermal_aware:
                                    # 热感知模式：选择能更好分散热量的方向
                                    layout_center_x = self.layout_width / 2
                                    layout_center_y = self.layout_height / 2
                                    
                                    # 计算到布局中心的距离
                                    dist_to_center = ((center_x - layout_center_x)**2 + (center_y - layout_center_y)**2)**0.5
                                    
                                    # 选择远离中心的方向进行分离
                                    if center_x < layout_center_x:
                                        # 在左半部分，向右分离
                                        m1['cx'] = center_x - min_distance / 2
                                        m2['cx'] = center_x + min_distance / 2
                                    else:
                                        # 在右半部分，向左分离
                                        m1['cx'] = center_x + min_distance / 2
                                        m2['cx'] = center_x - min_distance / 2
                                    
                                    if center_y < layout_center_y:
                                        # 在下半部分，向上分离
                                        m1['cy'] = center_y - min_distance / 2
                                        m2['cy'] = center_y + min_distance / 2
                                    else:
                                        # 在上半部分，向下分离
                                        m1['cy'] = center_y + min_distance / 2
                                        m2['cy'] = center_y - min_distance / 2
                                else:
                                    # 普通模式：沿对角线分离
                                    m1['cx'] = center_x - min_distance / 2
                                    m1['cy'] = center_y - min_distance / 2
                                    m2['cx'] = center_x + min_distance / 2
                                    m2['cy'] = center_y + min_distance / 2
                            elif move1:
                                # 只移动第一个模块，热感知移动
                                if thermal_aware:
                                    # 选择远离布局中心的方向
                                    layout_center_x = self.layout_width / 2
                                    layout_center_y = self.layout_height / 2
                                    
                                    if m1['cx'] < layout_center_x:
                                        m1['cx'] += min_distance
                                    else:
                                        m1['cx'] -= min_distance
                                    
                                    if m1['cy'] < layout_center_y:
                                        m1['cy'] += min_distance
                                    else:
                                        m1['cy'] -= min_distance
                                else:
                                    m1['cx'] += min_distance
                                    m1['cy'] += min_distance
                            elif move2:
                                # 只移动第二个模块，热感知移动
                                if thermal_aware:
                                    # 选择远离布局中心的方向
                                    layout_center_x = self.layout_width / 2
                                    layout_center_y = self.layout_height / 2
                                    
                                    if m2['cx'] < layout_center_x:
                                        m2['cx'] += min_distance
                                    else:
                                        m2['cx'] -= min_distance
                                    
                                    if m2['cy'] < layout_center_y:
                                        m2['cy'] += min_distance
                                    else:
                                        m2['cy'] -= min_distance
                                else:
                                    m2['cx'] += min_distance
                                    m2['cy'] += min_distance
                            
                            moved_any = True
            
            if not moved_any:
                break
        
        # 检查合法化对热分布的影响
        if hasattr(self, 'run_hotspot') and self.run_hotspot and initial_thermal > 0:
            final_thermal = self.thermal_cost(legalized)
            # 如果热成本显著增加，记录警告（但不阻止合法化，因为约束满足更重要）
            if final_thermal > initial_thermal * 1.5:  # 热成本增加超过50%
                print(f"警告: 合法化过程导致热成本从 {initial_thermal:.2f} 增加到 {final_thermal:.2f}")
        
        return legalized
    
    def check_collision(self, modules, die_layer):
        """检查指定Die层中的芯粒是否有碰撞"""
        die_modules = {name: m for name, m in modules.items() 
                      if self.die_assignments.get(name, 0) == die_layer}
        
        # 检查每对芯粒之间是否有碰撞
        module_names = list(die_modules.keys())
        for i in range(len(module_names)):
            name1 = module_names[i]
            m1 = die_modules[name1]
            
            # 考虑旋转后的实际尺寸
            rotation1 = m1.get('rotation', 0)
            if rotation1 in [1, 3]:  # 90度或270度旋转
                w1, h1 = m1['h'], m1['w']
            else:
                w1, h1 = m1['w'], m1['h']
            
            x1_min = m1['cx'] - w1 / 2
            x1_max = m1['cx'] + w1 / 2
            y1_min = m1['cy'] - h1 / 2
            y1_max = m1['cy'] + h1 / 2
            
            for j in range(i + 1, len(module_names)):
                name2 = module_names[j]
                m2 = die_modules[name2]
                
                # 考虑旋转后的实际尺寸
                rotation2 = m2.get('rotation', 0)
                if rotation2 in [1, 3]:  # 90度或270度旋转
                    w2, h2 = m2['h'], m2['w']
                else:
                    w2, h2 = m2['w'], m2['h']
                
                x2_min = m2['cx'] - w2 / 2
                x2_max = m2['cx'] + w2 / 2
                y2_min = m2['cy'] - h2 / 2
                y2_max = m2['cy'] + h2 / 2
                
                # 检查碰撞（考虑最小间距）
                if (x1_max + self.min_spacing > x2_min and 
                    x1_min < x2_max + self.min_spacing and 
                    y1_max + self.min_spacing > y2_min and 
                    y1_min < y2_max + self.min_spacing):
                    return True  # 有碰撞
        
        return False  # 无碰撞
    
    def check_boundary(self, modules, die_layer):
        """检查指定Die层中的芯粒是否超出边界"""
        for name, m in modules.items():
            if self.die_assignments.get(name, 0) == die_layer:
                # 考虑旋转后的实际尺寸
                rotation = m.get('rotation', 0)
                if rotation in [1, 3]:  # 90度或270度旋转
                    w_rot, h_rot = m['h'], m['w']
                else:
                    w_rot, h_rot = m['w'], m['h']
                
                x_min = m['cx'] - w_rot / 2
                x_max = m['cx'] + w_rot / 2
                y_min = m['cy'] - h_rot / 2
                y_max = m['cy'] + h_rot / 2
                
                # 检查是否超出边界（考虑最小边界距离）
                if (x_min < self.min_boundary or 
                    x_max > self.layout_width - self.min_boundary or 
                    y_min < self.min_boundary or 
                    y_max > self.layout_height - self.min_boundary):
                    return False  # 超出边界
        
        return True  # 在边界内
    
    def total_cost(self, modules, nets):
        """计算总成本，结合线长和温度，增强平衡机制"""
        hpwl = self.improved_hpwl_cost(nets, modules)
        thermal = self.thermal_cost(modules)
        # 功耗驱动的热代理（减少HotSpot噪声、提供梯度信号）
        thermal_proxy = self._power_repulsion_proxy(modules)
        
        # 增强的动态权重调整：更智能的平衡机制
        # 计算相对改善潜力
        hpwl_normalized = hpwl / 1000000.0  # 归一化线长到百万级别
        thermal_normalized = thermal / 1000.0  # 归一化热成本到千级别
        
        # 基于归一化值计算权重
        if thermal > 10000:  # 极高温度，强烈优先温度
            hpwl_weight = 0.15
            thermal_weight = 7.5
        elif thermal > 5000:  # 高温，明显重视温度
            hpwl_weight = 0.3
            thermal_weight = 6.5
        elif thermal > 2000:  # 中等温度，适度偏重温度
            hpwl_weight = 0.6
            thermal_weight = 3.5
        elif thermal > 500:  # 低温但仍有改善空间
            hpwl_weight = 0.9
            thermal_weight = 2.2
        else:  # 极低温，主要优化线长
            hpwl_weight = 1.1
            thermal_weight = 1.0
        
        # 添加自适应调整：根据当前优化阶段调整权重
        if hasattr(self, '_optimization_iteration'):
            # 分阶段权重：前半段更重温度，后半段逐步提升HPWL权重
            progress = min(1.0, self._optimization_iteration / 2000.0)
            if progress < 0.5:
                thermal_weight *= 1.6
            elif progress < 0.8:
                thermal_weight *= 1.25
                hpwl_weight *= 1.05
            else:
                hpwl_weight *= 1.2
        
        # 将热代理以较小权重加入，稳定温度优化方向
        total = hpwl * hpwl_weight + thermal * thermal_weight + thermal_proxy
        
        return total
    
    def run_optimization(self, iterations=20000, use_simulated_annealing=False):
        """运行完整的优化流程"""
        # 解析输入文件
        self.parse_inputs()
        
        # 初始布局
        self.heuristic_thermal_optimization(self.modules, self.nets)
        
        # 评估初始解
        initial_hpwl = self.improved_hpwl_cost(self.nets, self.modules)
        initial_thermal = self.thermal_cost(self.modules)
        
        print(f'\n初始布局评估:')
        print(f'  - HPWL: {initial_hpwl:,.0f} um')
        print(f'  - 热成本: {initial_thermal:.2f}')
        
        if use_simulated_annealing:
            # 在高温场景下先进行多轮强制热分散
            if initial_thermal > 5000:
                for _ in range(3):
                    self.modules = self.forced_thermal_dispersion(self.modules)
                    # 分散后进行一次合法化，避免约束违规
                    for dl in range(self.max_die_layers):
                        self.modules = self.legalize_layout(self.modules, dl)
                    # 更新评估
                    initial_hpwl = self.improved_hpwl_cost(self.nets, self.modules)
                    initial_thermal = self.thermal_cost(self.modules)
                    # 若已明显下降则可提前结束预处理
                    if initial_thermal <= 5000:
                        break
            # 使用模拟退火算法进行深度优化
            print(f'\n开始模拟退火优化 (迭代次数: {iterations})...')
            optimized = self.simulated_annealing_optimization(
                self.modules, 
                self.nets, 
                initial_temp=1000.0, 
                final_temp=1.0, 
                alpha=0.99, 
                max_iterations=iterations
            )
        else:
            # 尝试MILP优化
            optimized = self.milp_thermal_optimization(self.modules, self.nets)
        
        # 评估优化后解
        final_hpwl = self.improved_hpwl_cost(self.nets, optimized)
        final_thermal = self.thermal_cost(optimized)
        
        print(f'\n{'='*50}')
        print(f'测试用例 {self.case_name} 优化结果:')
        print(f'  - 初始HPWL: {initial_hpwl:,.0f} um')
        print(f'  - 最终HPWL: {final_hpwl:,.0f} um (改善: {initial_hpwl - final_hpwl:,.0f})')
        print(f'  - 初始热成本: {initial_thermal:.2f}')
        print(f'  - 最终热成本: {final_thermal:.2f} (改善: {initial_thermal - final_thermal:.2f})')
        print(f'  - 优化算法: {"模拟退火" if use_simulated_annealing else "启发式/MILP"}')
        print(f'{'='*50}')
        
        # 保存结果（保存前强制合规修正）
        optimized_fixed = self.verify_and_fix_compliance(optimized)
        self.save_position_file(optimized_fixed)
        
        return optimized_fixed
    
    def save_position_file(self, modules):
        """保存符合赛题要求的.positions文件"""
        position_file = os.path.join(self.output_dir, f'{self.case_name}.positions')
        
        # 计算最小左下角坐标，确保所有坐标都是非负的
        min_x = float('inf')
        min_y = float('inf')
        for m in modules.values():
            cx, cy = m['cx'], m['cy']
            w, h = m['w'], m['h']
            rotation = m.get('rotation', 0)
            
            # 根据旋转角度计算实际的宽高
            if rotation in [1, 3]:
                w_rot, h_rot = h, w
            else:
                w_rot, h_rot = w, h
            
            x_min = cx - w_rot / 2
            y_min = cy - h_rot / 2
            min_x = min(min_x, x_min)
            min_y = min(min_y, y_min)
        
        # 计算偏移量，确保最小坐标为0或正数
        x_offset = max(0.0, -min_x)
        y_offset = max(0.0, -min_y)
        
        with open(position_file, 'w') as f:
            for name, m in modules.items():
                cx, cy = m['cx'], m['cy']
                w, h = m['w'], m['h']
                rotation = m.get('rotation', 0)

                # 根据旋转角度计算实际的宽高
                if rotation in [1, 3]:
                    w_rot, h_rot = h, w
                else:
                    w_rot, h_rot = w, h

                # 计算原始左下角和右上角坐标
                x_min_original = cx - w_rot / 2
                y_min_original = cy - h_rot / 2
                x_max_original = cx + w_rot / 2
                y_max_original = cy + h_rot / 2
                
                # 应用偏移量，确保所有坐标非负
                x_min = x_min_original + x_offset
                y_min = y_min_original + y_offset
                x_max = x_max_original + x_offset
                y_max = y_max_original + y_offset

                # 根据旋转角度计算四个角点坐标
                if rotation == 0:  # 0度
                    p1 = (x_min, y_min)
                    p2 = (x_min, y_max)
                    p3 = (x_max, y_max)
                    p4 = (x_max, y_min)
                elif rotation == 1:  # 90度
                    p1 = (x_min, y_min)
                    p2 = (x_max, y_min)
                    p3 = (x_max, y_max)
                    p4 = (x_min, y_max)
                elif rotation == 2:  # 180度
                    p1 = (x_max, y_max)
                    p2 = (x_max, y_min)
                    p3 = (x_min, y_min)
                    p4 = (x_min, y_max)
                elif rotation == 3:  # 270度
                    p1 = (x_max, y_max)
                    p2 = (x_min, y_max)
                    p3 = (x_min, y_min)
                    p4 = (x_max, y_min)
                else:  # 默认0度
                    p1 = (x_min, y_min)
                    p2 = (x_min, y_max)
                    p3 = (x_max, y_max)
                    p4 = (x_max, y_min)
                
                # 写入文件，格式与.blocks文件一致
                f.write(f"{name} hardrectilinear 4 ({p1[0]:.2f}, {p1[1]:.2f}) ({p2[0]:.2f}, {p2[1]:.2f}) ({p3[0]:.2f}, {p3[1]:.2f}) ({p4[0]:.2f}, {p4[1]:.2f})\n")
        
        print(f'优化结果已保存到: {position_file}')
        return position_file


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='3D集成电路热感知芯粒布局优化器')
    parser.add_argument('--case', type=str, default='ATPlace_pub/cases/Case1', 
                        help='测试用例目录路径')
    parser.add_argument('--out', type=str, default='output', 
                        help='输出根目录路径')
    parser.add_argument('--no-hotspot', action='store_true', 
                        help='禁用HotSpot热仿真')
    parser.add_argument('--all-cases', action='store_true',
                        help='运行所有10个测试用例')
    parser.add_argument('--simulated-annealing', action='store_true',
                        help='使用模拟退火算法进行深度优化')
    parser.add_argument('--iterations', type=int, default=20000,
                        help='模拟退火迭代次数')
    
    args = parser.parse_args()
    
    try:
        if args.all_cases:
            # 运行所有10个测试用例
            print("=== 运行所有10个测试用例 ===")
            for i in range(1, 11):
                case_name = f"Case{i}"
                case_dir = f"ATPlace_pub/cases/{case_name}"
                
                if os.path.exists(case_dir):
                    print(f"\n{'='*50}")
                    print(f"正在处理测试用例: {case_name}")
                    print(f"{'='*50}")
                    
                    optimizer = ThermalAware3DOptimizer(
                        case_dir=case_dir,
                        output_dir=args.out,
                        hotspot=not args.no_hotspot
                    )
                    
                    result = optimizer.run_optimization(
                        iterations=args.iterations,
                        use_simulated_annealing=args.simulated_annealing
                    )
                    print(f"✅ 测试用例 {case_name} 完成！")
                else:
                    print(f"警告: 测试用例 {case_name} 不存在，跳过")
            
            print(f"\n{'='*50}")
            print("🎉 所有测试用例处理完成！")
            print(f"📁 结果保存在: {args.out}/")
            print(f"🔧 使用算法: {'模拟退火' if args.simulated_annealing else '启发式/MILP'}")
            if args.simulated_annealing:
                print(f"🔄 迭代次数: {args.iterations}")
            print(f"{'='*50}")
        else:
            # 运行单个测试用例
            optimizer = ThermalAware3DOptimizer(
                case_dir=args.case,
                output_dir=args.out,
                hotspot=not args.no_hotspot
            )
            
            result = optimizer.run_optimization(
                iterations=args.iterations,
                use_simulated_annealing=args.simulated_annealing
            )
            print(f"\n优化完成！结果保存在: {args.out}/{os.path.basename(args.case)}")
        
    except Exception as e:
        print(f"优化过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
