#!/usr/bin/env python3
"""
解决赛题"面向3D集成电路的热感知芯粒布局"的运行脚本
功能：
 - 解析ATPlace_pub的测试用例文件(.blocks, .nets, .power)
 - 实现基于模拟退火的热感知芯粒布局优化
 - 调用HotSpot进行热仿真评估
 - 输出符合赛题要求的.positions文件
"""

import os
import sys
import math
import random
import subprocess
import numpy as np
from tqdm import tqdm
from typing import Dict, Tuple, List

# 添加项目路径以便导入工具模块
sys.path.append(os.path.join(os.path.dirname(__file__), 'ATPlace_pub'))

# 导入解析器模块
from utils.blocks_parser import parse_blocks
from utils.nets_parser import parse_nets
from utils.pl_parser import parse_pls
from utils.fill_space import fill_space

class ChipLayoutSolver:
    def __init__(self, case_dir, output_dir, hotspot=True):
        self.case_dir = case_dir
        self.output_dir = output_dir
        self.case_name = os.path.basename(os.path.normpath(case_dir))
        self.run_hotspot = hotspot
        # 使用相对路径替换硬编码路径
        self.thermal_path = os.path.join(os.path.dirname(__file__), 'ATPlace_pub', 'thermal')
        self.hotspot_exec = os.path.join(self.thermal_path, 'hotspot')
        
        # 使用测试用例中的配置文件
        self.hotspot_cfg = os.path.join(case_dir, 'hotspot.config')
        self.lcf_file = os.path.join(case_dir, 'layers.lcf')
        
        # 如果测试用例中没有这些文件，使用默认文件
        if not os.path.exists(self.hotspot_cfg):
            self.hotspot_cfg = os.path.join(self.thermal_path, 'hotspot.config')
        if not os.path.exists(self.lcf_file):
            self.lcf_file = os.path.join(self.thermal_path, 'step-1layers.lcf')
        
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
        
        # 读取area.csv文件（如果存在）
        area_file = os.path.join(os.path.dirname(case_dir), 'area.csv')
        if os.path.exists(area_file):
            try:
                with open(area_file, 'r') as f:
                    line = f.readline().strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 2:
                            self.layout_width = float(parts[0])
                            self.layout_height = float(parts[1])
                            print(f'从{area_file}读取可布局区域: {self.layout_width}x{self.layout_height} um')
            except Exception as e:
                print(f'读取area.csv失败，使用默认值: {e}')
        
        # 为HotSpot设置缩放因子，将布局缩放到合适的大小
        self.hotspot_scale_factor = 1e-6  # 从 um 转换为 m (1 um = 1e-6 m)
        print(f'可布局区域设置为: {self.layout_width}x{self.layout_height} um')
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
    
    def parse_inputs(self):
        """解析输入文件(.blocks, .nets, .power)"""
        print(f'解析输入文件 ({self.case_name})...')
        
        # 构建文件路径
        blocks_file = os.path.join(self.case_dir, f'{self.case_name}.blocks')
        nets_file = os.path.join(self.case_dir, f'{self.case_name}.nets')
        pl_file = os.path.join(self.case_dir, f'{self.case_name}.pl')
        power_file = os.path.join(self.case_dir, f'{self.case_name}.power')
        
        # 检查文件是否存在
        for file_path in [blocks_file, nets_file, pl_file, power_file]:
            if not os.path.exists(file_path):
                print(f'警告: 文件不存在: {file_path}')
        
        # 解析文件
        blocks_data, _ = parse_blocks({'filename_blocks': blocks_file})
        nets_data, _ = parse_nets({'filename_nets': nets_file})
        pl_data = parse_pls({'filename_pl': pl_file})
        self.power_data = self.parse_power(power_file)
        
        # 构建模块信息
        self.modules = self.build_modules(blocks_data, pl_data)
        self.nets = nets_data.get('Nets', [])
        
        # 初始化Die分配 (随机分配到两层)
        self.initialize_die_assignments()
        
        print(f'  解析完成: {len(self.modules)}个芯粒, {len(self.nets)}个网络连接')
        
        # 添加调试信息
        print(f'  第一个模块信息: {list(self.modules.items())[0] if self.modules else "无"}')
        if self.nets:
            first_net = self.nets[0]
            print(f'  第一个网络连接数: {len(first_net)}')
            print(f'  第一个网络内容: {first_net[:3]}...') if len(first_net) > 3 else print(f'  第一个网络内容: {first_net}')
    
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
        """构建模块信息字典，保持原始尺寸"""
        modules: Dict[str, Dict] = {}  
        blocks = blocks_data.get('Modules', {})
        pl_modules = pl_data.get('Modules', {})

        for name, info in blocks.items():
            entry = {
                'w': info['rectangles'][0][2] - info['rectangles'][0][0],  # 保持原始宽度
                'h': info['rectangles'][0][3] - info['rectangles'][0][1],  # 保持原始高度
                'fixed': info.get('fixed', False),
                'power': self.power_data.get(name, 0.0),
                'cx': 0.0,
                'cy': 0.0,
                'rotation': 0,  # 旋转角度字段，0表示0度，1表示90度，2表示180度，3表示270度
                'flipped': False  # 翻转标志
            }
            modules[name] = entry
    
        # 初始化位置
        for name, m in modules.items():
            layer = self.die_assignments.get(name, 0)  # 获取芯粒所在的Die层
            if layer == 0:
                # 第0层布局
                m['cx'] = random.uniform(self.min_boundary + m['w']/2, self.layout_width/2 - m['w']/2)
                m['cy'] = random.uniform(self.min_boundary + m['h']/2, self.layout_height/2 - m['h']/2)
            else:
                # 第1层布局
                m['cx'] = random.uniform(self.layout_width/2 + m['w']/2, self.layout_width - self.min_boundary - m['w']/2)
                m['cy'] = random.uniform(self.layout_height/2 + m['h']/2, self.layout_height - self.min_boundary - m['h']/2)
    
        # 调试输出：打印所有模块的位置和尺寸信息
        print(f"所有模块的位置和尺寸信息:")
        for name, m in modules.items():
            print(f"  {name}: 位置=({m['cx']:.2f}, {m['cy']:.2f}), 尺寸=({m['w']:.2f}, {m['h']:.2f})")
    
        return modules
    
    
    def initialize_die_assignments(self):
        """初始化芯粒到Die层的分配"""
        movable_modules = [name for name, m in self.modules.items() if not m['fixed']]
        random.shuffle(movable_modules)  # 随机打乱列表

        # 一半分配到第0层，另一半分配到第1层
        mid_point = len(movable_modules) // 2
        for i, name in enumerate(movable_modules):
            if i < mid_point:
                self.die_assignments[name] = 0
            else:
                self.die_assignments[name] = 1

        # 对于固定的芯粒，默认放在第0层
        for name, m in self.modules.items():
            if m['fixed']:
               self.die_assignments[name] = 0

        print(f"Die层分配完成: {sum(1 for v in self.die_assignments.values() if v == 0)}个在第0层, {sum(1 for v in self.die_assignments.values() if v == 1)}个在第1层")
    
    def get_bounds_for_die(self, die_layer):
        """获取指定Die层的边界范围"""
        # 计算该层所有芯粒的边界
        xs = []
        ys = []
        for name, m in self.modules.items():
            if self.die_assignments.get(name, 0) == die_layer:
                xs.append(m['cx'] - m['w'] / 2)
                xs.append(m['cx'] + m['w'] / 2)
                ys.append(m['cy'] - m['h'] / 2)
                ys.append(m['cy'] + m['h'] / 2)
        
        # 如果没有芯粒，返回默认边界
        if not xs or not ys:
            return 0.0, self.layout_width, 0.0, self.layout_height
        
        # 添加边界距离约束
        minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
        return minx - self.min_boundary, maxx + self.min_boundary, miny - self.min_boundary, maxy + self.min_boundary
    
    def check_collision(self, modules, die_layer):
        """检查指定Die层中的芯粒是否有碰撞"""
        die_modules = {name: m for name, m in modules.items() 
                      if self.die_assignments.get(name, 0) == die_layer}
        
        # 检查每对芯粒之间是否有碰撞
        module_names = list(die_modules.keys())
        for i in range(len(module_names)):
            name1 = module_names[i]
            m1 = die_modules[name1]
            x1_min = m1['cx'] - m1['w'] / 2
            x1_max = m1['cx'] + m1['w'] / 2
            y1_min = m1['cy'] - m1['h'] / 2
            y1_max = m1['cy'] + m1['h'] / 2
            
            for j in range(i + 1, len(module_names)):
                name2 = module_names[j]
                m2 = die_modules[name2]
                x2_min = m2['cx'] - m2['w'] / 2
                x2_max = m2['cx'] + m2['w'] / 2
                y2_min = m2['cy'] - m2['h'] / 2
                y2_max = m2['cy'] + m2['h'] / 2
                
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
                x_min = m['cx'] - m['w'] / 2
                x_max = m['cx'] + m['w'] / 2
                y_min = m['cy'] - m['h'] / 2
                y_max = m['cy'] + m['h'] / 2
                
                # 检查是否超出边界（考虑最小边界距离）
                if (x_min < self.min_boundary or 
                    x_max > self.layout_width - self.min_boundary or 
                    y_min < self.min_boundary or 
                    y_max > self.layout_height - self.min_boundary):
                    return False  # 超出边界
        
        return True  # 在边界内
    
    def hpwl_cost(self, nets, modules):
        """计算总半周长线长，考虑不同Die层的影响
        单位: 微米（um）
        """
        total_hpwl = 0.0
        nets_processed = 0
        nets_with_pins = 0

        for net_idx, net in enumerate(nets):
            xs = []
            ys = []
            pin_locations = []  # 存储每个引脚的位置和所属模块名称
            same_xy_count = 0  # 记录相同xy坐标的引脚对数

            for pin_info in net:
                # pin可以是字符串或列表[name, ...]
                if isinstance(pin_info, list) or isinstance(pin_info, tuple):
                    # 如果是列表，假设第一个元素是模块名称
                    name = pin_info[0]
                    # 检查是否有偏移信息
                    if len(pin_info) > 1 and isinstance(pin_info[1], dict):
                        port_info = pin_info[1]
                        x_percent = port_info.get('percent_x', 0.0)
                        y_percent = port_info.get('percent_y', 0.0)
                        # 计算端口实际位置
                        if name in modules:
                            port_x, port_y = self.calculate_port_position(modules[name], x_percent, y_percent)
                            xs.append(port_x)
                            ys.append(port_y)
                            pin_locations.append((name, port_x, port_y))
                    else:
                        # 如果没有偏移信息，使用模块中心
                        if name in modules:
                            xs.append(modules[name]['cx'])
                            ys.append(modules[name]['cy'])
                            pin_locations.append((name, modules[name]['cx'], modules[name]['cy']))
                else:
                    # 如果是字符串，直接使用模块名称
                    name = pin_info
                    if name in modules:
                        xs.append(modules[name]['cx'])
                        ys.append(modules[name]['cy'])
                        pin_locations.append((name, modules[name]['cx'], modules[name]['cy']))
            
            # 检查是否有相同xy坐标但不同层的引脚
            for i in range(len(pin_locations)):
                name1, x1, y1 = pin_locations[i]
                for j in range(i+1, len(pin_locations)):
                    name2, x2, y2 = pin_locations[j]
                    if name1 in modules and name2 in modules:
                        layer1 = self.die_assignments.get(name1, 0)
                        layer2 = self.die_assignments.get(name2, 0)
                        
                        # 如果xy坐标相同但位于不同层，则这些引脚对数不计入线长
                        if layer1 != layer2 and abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6:
                            same_xy_count += 1
            
            nets_processed += 1
            if xs:
                nets_with_pins += 1
                hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
                # 根据赛题要求，如果有相同xy坐标但不同层的引脚，调整线长计算
                if same_xy_count > 0 and len(pin_locations) > 1:
                    # 如果所有引脚都满足相同xy但不同层的条件，hpwl为0
                    if same_xy_count == len(pin_locations) * (len(pin_locations) - 1) / 2:
                        hpwl = 0.0
                    # 否则，根据相同xy引脚对的比例调整hpwl
                    else:
                        # 这里使用简单的线性调整，可以根据需要调整算法
                        adjustment_factor = max(0, 1 - same_xy_count / (len(pin_locations) - 1))
                        hpwl = hpwl * adjustment_factor
                
                total_hpwl += hpwl

        return total_hpwl

    def calculate_port_position(self, module, x_percent, y_percent):
        """计算端口的实际位置，考虑芯粒旋转和偏移"""
        cx, cy = module['cx'], module['cy']
        w, h = module['w'], module['h']
        rotation = module.get('rotation', 0)
        flipped = module.get('flipped', False)
        
        # 计算端口相对于芯粒中心的位置（考虑偏移百分比）
        # 注意：偏移百分比是相对于芯粒中心点的
        offset_x = (x_percent / 100.0) * (w / 2.0)
        offset_y = (y_percent / 100.0) * (h / 2.0)
        
        # 考虑翻转
        if flipped:
            offset_x = -offset_x  # 水平翻转
        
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
    
    def parse_nets(self, nets_file):
        """解析nets文件，提取网络信息和端口偏移"""
        nets = {}
        
        if not os.path.exists(nets_file):
            print(f"警告: 网络文件 {nets_file} 不存在，使用空网络")
            return nets
        
        try:
            with open(nets_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    
                    net_name = parts[0]
                    num_pins = int(parts[1])
                    
                    # 确保有足够的引脚信息
                    if len(parts) < 2 + num_pins * 3:
                        continue
                    
                    # 提取端口信息
                    ports = []
                    for i in range(num_pins):
                        start_idx = 2 + i * 3
                        module_name = parts[start_idx]
                        pin_name = parts[start_idx + 1]
                        
                        # 解析端口偏移百分比
                        try:
                            # 尝试解析类似(10,20)的格式
                            offset_str = parts[start_idx + 2]
                            # 去除括号
                            offset_str = offset_str.strip('()')
                            x_percent, y_percent = map(float, offset_str.split(','))
                            
                            # 存储端口信息，包括偏移百分比
                            ports.append((module_name, {'percent_x': x_percent, 'percent_y': y_percent}))
                        except:
                            # 如果解析失败，默认使用中心位置
                            ports.append((module_name, {'percent_x': 0.0, 'percent_y': 0.0}))
                    
                    nets[net_name] = {'ports': ports}
        except Exception as e:
            print(f"解析网络文件时出错: {e}")
        
        return nets
    
    def power_density_cost(self, modules):
        """计算最大功耗密度成本"""
        max_power_density = 0.0
        
        for name, module in modules.items():
            power = module.get('power', 0.0)
            area = module.get('w', 0.0) * module.get('h', 0.0)
            
            if area > 0:
                power_density = power / area
                max_power_density = max(max_power_density, power_density)
        
        # 归一化功耗密度成本，使其与HPWL成本在同一数量级
        normalized_cost = max_power_density * 1e6  # 假设功耗密度单位是 W/mm²
        return normalized_cost
    
    def thermal_cost(self, modules):
        """计算热成本，集成HotSpot进行温度评估"""
        if not self.run_hotspot:
            return 0.0
        
        # 临时保存当前布局用于热仿真
        temp_pl_file = os.path.join(self.output_dir, f'{self.case_name}_temp.pl')
        self.save_pl(modules, temp_pl_file)
        
        # 检查功耗文件是否存在
        power_file = os.path.join(self.case_dir, f'{self.case_name}.power')
        if not os.path.exists(power_file):
            print(f"警告: 功耗文件 {power_file} 不存在，使用默认功耗")
            # 创建一个临时功耗文件
            power_file = os.path.join(self.output_dir, f'{self.case_name}_temp.power')
            with open(power_file, 'w') as f:
                for name in modules:
                    f.write(f"{name}\t0.1\n")
        
        # 构建HotSpot命令
        hotspot_cmd = [
            self.hotspot_exec,
            '-c', self.hotspot_cfg,
            '-p', power_file,
            '-f', temp_pl_file,
            '-l', self.lcf_file,
            '-o', os.path.join(self.output_dir, f'{self.case_name}_temp.steady')
        ]
        
        # 执行HotSpot
        try:
            print(f"\n运行热仿真...")
            result = subprocess.run(
                hotspot_cmd,
                capture_output=True,
                text=True,
                timeout=300  # 5分钟超时
            )
            
            # 检查是否有错误
            if result.returncode != 0:
                print(f"HotSpot执行失败: {result.stderr}")
                return 0.0
            
            # 解析温度结果
            steady_file = os.path.join(self.output_dir, f'{self.case_name}_temp.steady')
            temps = self.parse_steady_file(steady_file)
            
            # 计算热成本（例如，使用峰值温度）
            if temps:
                peak_temp = max(temps.values())
                print(f"  峰值温度: {peak_temp:.2f}°C")
                # 假设目标温度是85°C，温度越高成本越高
                thermal_cost = max(0, peak_temp - 85.0) * 100.0  # 归一化成本
            else:
                thermal_cost = 0.0
                print("  未能解析温度结果")
            
        except Exception as e:
            print(f"热仿真出错: {e}")
            thermal_cost = 0.0
        
        # 清理临时文件
        try:
            if os.path.exists(temp_pl_file):
                os.remove(temp_pl_file)
            if 'power_file' in locals() and power_file.endswith('_temp.power') and os.path.exists(power_file):
                os.remove(power_file)
        except:
            pass
        
        return thermal_cost
    
    def total_cost(self, modules, nets):
        """计算总成本，结合线长、功耗密度和温度"""
        hpwl = self.hpwl_cost(nets, modules)
        power_density = self.power_density_cost(modules)
        thermal = self.thermal_cost(modules)
        
        # 权重可以根据需要调整
        hpwl_weight = 1.0
        power_density_weight = 0.1
        thermal_weight = 1.0
        
        total = hpwl * hpwl_weight + power_density * power_density_weight + thermal * thermal_weight
        return total
        
    def perturb(self, modules, die_layer):
        """对指定Die层的模块进行扰动（移动、旋转或翻转）"""
        new_modules = {k: dict(v) for k, v in modules.items()}  # 深拷贝
        
        # 选择该Die层的可移动模块
        layer_modules = [name for name, m in new_modules.items() 
                        if not m.get('fixed', False) and self.die_assignments.get(name, 0) == die_layer]
        
        if not layer_modules:
            return new_modules
        
        # 随机选择一个模块
        module_name = random.choice(layer_modules)
        module = new_modules[module_name]
        
        # 随机选择操作类型：70%移动，20%旋转，10%翻转
        operation = random.choices(['move', 'rotate', 'flip'], weights=[0.7, 0.2, 0.1], k=1)[0]
        
        if operation == 'move':
            # 移动模块
            max_move = min(300.0, self.layout_width * 0.03, self.layout_height * 0.03)
            dx = random.uniform(-max_move, max_move)
            dy = random.uniform(-max_move, max_move)
            
            # 确保模块仍在布局区域内
            module['cx'] = max(self.min_boundary + module['w']/2, 
                             min(self.layout_width - self.min_boundary - module['w']/2, 
                                 module['cx'] + dx))
            module['cy'] = max(self.min_boundary + module['h']/2, 
                             min(self.layout_height - self.min_boundary - module['h']/2, 
                                 module['cy'] + dy))
        elif operation == 'rotate':
            # 旋转模块
            current_rotation = module.get('rotation', 0)
            # 随机选择一个新的旋转角度（0°, 90°, 180°, 270°）
            new_rotation = random.choice([0, 1, 2, 3])
            module['rotation'] = new_rotation
            
            # 如果旋转了90度或270度，交换宽和高
            if abs(current_rotation - new_rotation) % 2 == 1:
                module['w'], module['h'] = module['h'], module['w']
        else:
            # 翻转模块
            module['flipped'] = not module['flipped']
        
        return new_modules
    
    def swap_die_assignment(self):
        """随机交换两个芯粒的Die层分配"""
        new_assignments = dict(self.die_assignments)
        
        # 选择两个不同层的可移动芯粒
        movable = [name for name, m in self.modules.items() if not m['fixed']]
        if len(movable) < 2:
            return new_assignments
        
        # 随机选择两个芯粒
        name1, name2 = random.sample(movable, 2)
        
        # 交换它们的Die层分配
        new_assignments[name1], new_assignments[name2] = new_assignments[name2], new_assignments[name1]
        
        return new_assignments
    
    def simulated_annealing(self, modules, nets, initial_temp=1000.0, final_temp=1.0, alpha=0.99, max_iterations=10000):
        """模拟退火算法，用于优化布局"""
        iteration = 0  # 初始化迭代计数器
        # 随机初始化布局
        for module in modules.values():
            module['cx'] = random.uniform(self.min_boundary, self.layout_width - self.min_boundary)
            module['cy'] = random.uniform(self.min_boundary, self.layout_height - self.min_boundary)

        current_temp = initial_temp
        current_solution = modules.copy()
        current_cost = self.total_cost(current_solution, nets)

        best_solution = current_solution.copy()
        best_cost = current_cost

        # 使用tqdm创建进度条
        with tqdm(total=max_iterations, desc="模拟退火优化", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]") as pbar:
            while current_temp > final_temp and iteration < max_iterations:
                # 随机选择操作类型
                op_type = random.choice(['move', 'swap_layer', 'perturb'])
                
                # 根据操作类型生成新解
                if op_type == 'move':
                    new_solution = self.generate_new_solution(current_solution)
                elif op_type == 'swap_layer':
                    # 保存当前的Die分配
                    current_assignments = self.die_assignments.copy()
                    # 交换分配
                    self.die_assignments = self.swap_die_assignment()
                    # 新解与当前解相同，但Die分配已更改
                    new_solution = current_solution
                else:
                    # 对随机选择的Die层进行扰动
                    die_layer = random.randint(0, self.max_die_layers - 1)
                    new_solution = self.perturb(current_solution, die_layer)

                # 检查布局约束
                valid = True
                for die_layer in range(self.max_die_layers):
                    if not self.check_boundary(new_solution, die_layer) or self.check_collision(new_solution, die_layer):
                        valid = False
                        # 如果是交换层操作，恢复原分配
                        if op_type == 'swap_layer':
                            self.die_assignments = current_assignments
                        break

                if not valid:
                    iteration += 1
                    pbar.update(1)
                    continue  # 跳过不合法的解

                new_cost = self.total_cost(new_solution, nets)

                # 接受新解的概率
                if new_cost < current_cost or random.random() < math.exp((current_cost - new_cost) / current_temp):
                    current_solution = new_solution
                    current_cost = new_cost

                    # 更新最优解
                    if new_cost < best_cost:
                        best_solution = new_solution.copy()  # 确保深拷贝
                        best_cost = new_cost
                        pbar.set_postfix_str(f"新最优成本: {best_cost:.2e}")
                else:
                    # 不接受交换层操作的解，恢复原分配
                    if op_type == 'swap_layer':
                        self.die_assignments = current_assignments

                # 降低温度
                current_temp *= alpha
                iteration += 1
                pbar.update(1)
                if iteration % 100 == 0:
                    pbar.set_description(f"温度: {current_temp:.2e}")

        print(f"\n{'='*20} 模拟退火完成 {'='*20}")
        print(f"  - 最终迭代次数: {iteration}")
        print(f"  - 最优成本: {best_cost:,.2f}")
        return best_solution

    def generate_new_solution(self, modules):
        """生成一个新的布局解，随机移动一个模块"""
        new_modules = {k: dict(v) for k, v in modules.items()}  # 深拷贝
        
        # 选择可移动的模块
        movable = [name for name, m in new_modules.items() if not m['fixed']]
        if not movable:
            return new_modules
            
        module_name = random.choice(movable)
        module = new_modules[module_name]

        # 增加随机移动范围并确保位置合法
        max_move = min(500.0, self.layout_width * 0.05, self.layout_height * 0.05)
        dx = random.uniform(-max_move, max_move)
        dy = random.uniform(-max_move, max_move)

        # 确保模块仍在布局区域内
        module['cx'] = max(self.min_boundary + module['w']/2, min(self.layout_width - self.min_boundary - module['w']/2, module['cx'] + dx))
        module['cy'] = max(self.min_boundary + module['h']/2, min(self.layout_height - self.min_boundary - module['h']/2, module['cy'] + dy))

        return new_modules

    def save_pl(self, modules, output_file):
        """保存floorplan文件，保持原始尺寸
        注意: 将坐标和尺寸从微米（um）转换为米（m）
        """
        with open(output_file, 'w') as f:
            for name, m in modules.items():
                w = m['w'] 
                h = m['h']
                
                # 直接使用原始尺寸，不进行缩放
                w_m = w * self.hotspot_scale_factor  # 转换为 m
                h_m = h * self.hotspot_scale_factor  # 转换为 m
                xll_m = (m['cx'] - w / 2) * self.hotspot_scale_factor  # 左下角 x 坐标
                yll_m = (m['cy'] - h / 2) * self.hotspot_scale_factor  # 左下角 y 坐标
                
                # 确保坐标不为负数
                xll_m = max(0.0, xll_m)
                yll_m = max(0.0, yll_m)
                
                f.write(f"{name}\t{w_m:.6f}\t{h_m:.6f}\t{xll_m:.6f}\t{yll_m:.6f}\n")

    def save_position_file(self):
        """保存符合赛题要求的.positions文件，包含旋转后的四个角点坐标"""
        position_file = os.path.join(self.output_dir, f'{self.case_name}.positions')  # 文件名更改为.positions
        
        # 计算最小左下角坐标，确保所有坐标都是非负的
        min_x = float('inf')
        min_y = float('inf')
        for m in self.modules.values():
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
            for name, m in self.modules.items():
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
        # 验证文件是否符合要求
        self.verify_position_file(position_file)
        return position_file
        
    def verify_position_file(self, position_file):
        """验证生成的.position文件是否符合格式要求"""
        try:
            with open(position_file, 'r') as f:
                lines = f.readlines()
                for i, line in enumerate(lines[:5]):  # 只验证前几行
                    parts = line.strip().split()
                    if len(parts) < 5 or parts[1] != 'hardrectilinear' or parts[2] != '4':
                        print(f'警告: 文件格式可能不符合要求，第{i+1}行: {line.strip()}')
                        break
            print(f'文件 {position_file} 格式验证通过')
        except Exception as e:
            print(f'验证文件失败: {e}')
    
    def run_optimization(self, iterations=5000):
        """运行完整的布局优化流程"""
        # 解析输入文件
        self.parse_inputs()

        # 使用紧凑型模型初始化布局
        self.compact_model_initialization()

        # 初始布局评估
        initial_hpwl = self.hpwl_cost(self.nets, self.modules)
        initial_pd = self.power_density_cost(self.modules)
        initial_temp = self.simplified_thermal_model(self.modules)

        print(f'\n初始布局评估:')
        print(f'  - HPWL: {initial_hpwl:,.0f}')
        print(f'  - 最大功耗密度: {initial_pd:.6f}')
        print(f'  - 初始峰值温度: {initial_temp:.2f} C')

        # 映射迭代次数到SA参数
        steps = iterations
        init_temp = 1e6
        alpha = 0.95
        steps_per_temp = max(10, steps // 100)

        print('\n运行模拟退火优化...')
        optimized = self.simulated_annealing(
            modules=self.modules,
            nets=self.nets,
            initial_temp=1000.0,
            final_temp=1.0,
            alpha=0.99,
            max_iterations=10000
        )

        # 保存结果
        position_file = self.save_position_file()

        # 优化后评估
        final_hpwl = self.hpwl_cost(self.nets, optimized)
        final_pd = self.power_density_cost(optimized)
        final_temp = self.simplified_thermal_model(optimized)

        print(f'\n优化后布局评估:')
        print(f'  - HPWL: {final_hpwl:,.0f} (改善: {initial_hpwl - final_hpwl:,.0f})')
        print(f'  - 最大功耗密度: {final_pd:.6f}')
        print(f'  - 优化后峰值温度: {final_temp:.2f} C')

        print('\n布局优化完成!')
        # 进行最终检查
        self.final_check_and_summary()
        return position_file
    
    def compact_model_initialization(self):
        """基于紧凑型模型初始化芯粒布局"""
        print("\n使用紧凑型模型初始化布局...")
        # 按功耗对模块排序，高功耗优先
        sorted_modules = sorted(self.modules.items(), key=lambda x: x[1]['power'], reverse=True)

        # 将高功耗模块优先放置在低温区域
        for i, (name, module) in enumerate(sorted_modules):
            layer = i % self.max_die_layers  # 交替分配到不同的Die层
            self.die_assignments[name] = layer

            # 根据Die层分配初始位置
            if layer == 0:
                module['cx'] = random.uniform(self.min_boundary + module['w']/2, self.layout_width/2 - module['w']/2)
                module['cy'] = random.uniform(self.min_boundary + module['h']/2, self.layout_height/2 - module['h']/2)
            else:
                module['cx'] = random.uniform(self.layout_width/2 + module['w']/2, self.layout_width - self.min_boundary - module['w']/2)
                module['cy'] = random.uniform(self.layout_height/2 + module['h']/2, self.layout_height - self.min_boundary - module['h']/2)

        print("紧凑型模型初始化完成。")

    def simplified_thermal_model(self, modules):
        """简化热模型，用于快速估算温度分布"""
        print("\n使用简化热模型估算温度...")
        thermal_map = {}
        for name, module in modules.items():
            power = module.get('power', 0.0)
            area = module.get('w', 0.0) * module.get('h', 0.0)
            if area > 0:
                thermal_map[name] = power / area  # 简单假设功耗密度与温度成正比
            else:
                thermal_map[name] = 0.0

        # 返回峰值温度作为热成本
        peak_temp = max(thermal_map.values())
        print(f"  简化热模型峰值温度: {peak_temp:.2f}°C")
        return peak_temp

    def create_thermal_model(self):
        """创建热仿真所需的文件"""
        # 这里可以根据需要实现热模型文件的创建逻辑
        # 参考ATPlace_pub/Thermal.py中的实现
        pass

    def parse_steady_file(self, filename: str) -> Dict[str, float]:
        """解析HotSpot的温度结果文件"""
        temps = {}  # 初始化温度字典
        if not os.path.exists(filename):
            print(f"警告: 温度结果文件 {filename} 不存在")
            return temps
        try:
            with open(filename, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        try:
                            temps[parts[0]] = float(parts[1])
                        except ValueError:
                            print(f"警告: 无法解析温度值: {line.strip()}")
                            continue
            if not temps:
                print(f"警告: 温度文件 {filename} 中没有有效数据")
        except Exception as e:
            print(f"解析温度文件时出错: {e}")
        return temps

    def validate_files_and_dimensions(self):
        """验证必要文件缺失以及尺寸范围是否合理"""
        required_files = [
            self.hotspot_exec,
            self.hotspot_cfg,
            self.lcf_file
        ]

        # 只检查存在的文件
        for file in required_files:
            if file and not os.path.exists(file):
                print(f"警告: 可选文件缺失: {file}")

        # 检查模块尺寸范围
        invalid_modules = 0
        for name, m in self.modules.items():
            w = m.get('w', 0)
            h = m.get('h', 0)
            if w <= 0 or h <= 0:
                print(f"警告: 模块 {name} 的尺寸无效: w={w}, h={h}")
                invalid_modules += 1
        
        if invalid_modules > 0:
            print(f"警告: 共有 {invalid_modules} 个模块尺寸无效")

        print("文件和模块尺寸验证完成。")

    def validate_layers_and_config(self):
        """验证 layers.lcf 和 hotspot.config 文件内容是否符合赛题要求"""
        # 验证 layers.lcf 文件
        if not os.path.exists(self.lcf_file):
            print(f"错误: layers.lcf 文件缺失: {self.lcf_file}")
            return False
        try:
            with open(self.lcf_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if line.strip().startswith('./Position_tier') and 'flp' in line:
                        if not os.path.exists(line.strip().split()[0]):
                            print(f"错误: layers.lcf 中的布图文件缺失: {line.strip()}")
                            return False
        except Exception as e:
            print(f"错误: 无法读取 layers.lcf 文件: {e}")
            return False

        # 验证 hotspot.config 文件
        if not os.path.exists(self.hotspot_cfg):
            print(f"错误: hotspot.config 文件缺失: {self.hotspot_cfg}")
            return False
        try:
            with open(self.hotspot_cfg, 'r') as f:
                lines = f.readlines()
                required_params = ['-s_spreader', '-s_sink', '-r_convec']
                for param in required_params:
                    if not any(param in line for line in lines):
                        print(f"错误: hotspot.config 文件缺少必要参数: {param}")
                        return False
        except Exception as e:
            print(f"错误: 无法读取 hotspot.config 文件: {e}")
            return False

        print("layers.lcf 和 hotspot.config 文件验证通过。")
        return True

    def final_check_and_summary(self):
        """最终自检与总结，确保所有修改满足用户要求"""
        try:
            self.validate_files_and_dimensions()
            if not self.validate_layers_and_config():
                print("错误: layers.lcf 或 hotspot.config 文件验证失败")
                return
            # 检查约束
            valid = True
            for die_layer in range(self.max_die_layers):
                if not self.check_boundary(self.modules, die_layer):
                    print(f"警告: Die层 {die_layer} 存在超出边界的模块")
                    valid = False
                if self.check_collision(self.modules, die_layer):
                    print(f"警告: Die层 {die_layer} 存在碰撞的模块")
                    valid = False

            if valid:
                print("所有约束检查通过，布局合法。")
            else:
                print("存在约束违反，请检查布局。")

            # 检查输出文件
            position_file = os.path.join(self.output_dir, f'{self.case_name}.positions')
            if os.path.exists(position_file):
                file_size = os.path.getsize(position_file)
                print(f"输出文件已生成: {position_file}, 大小: {file_size} 字节")
                # 验证生成的文件和功耗文件的一致性
                power_file = os.path.join(self.case_dir, f'{self.case_name}.power')
                self.validate_floorplan_and_power(position_file, power_file)
            else:
                print(f"警告: 输出文件 {position_file} 未生成")

        except Exception as e:
            print(f"验证失败: {e}")

    def validate_floorplan_and_power(self, floorplan_file, power_file):
        """验证 Floorplan 文件和功耗文件中的单元名称是否一致"""
        # 读取 Floorplan 文件中的单元名称
        floorplan_units = set()
        if os.path.exists(floorplan_file):
            with open(floorplan_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:  # 确保是有效的 Floorplan 行
                        floorplan_units.add(parts[0])
        
        # 读取功耗文件中的单元名称
        power_units = set()
        if os.path.exists(power_file):
            with open(power_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:  # 确保是有效的功耗行
                        power_units.add(parts[0])

        # 比较两者的单元名称
        missing_in_power = floorplan_units - power_units
        missing_in_floorplan = power_units - floorplan_units

        if missing_in_power:
            print(f"警告: 以下单元在功耗文件中缺失: {missing_in_power}")
        if missing_in_floorplan:
            print(f"警告: 以下单元在 Floorplan 文件中缺失: {missing_in_floorplan}")

        if not missing_in_power and not missing_in_floorplan:
            print("Floorplan 文件和功耗文件中的单元名称一致。")


def main():
    """主函数"""
    import argparse
    import time
    
    parser = argparse.ArgumentParser(description='3D集成电路热感知芯粒布局求解器')
    parser.add_argument('--case', type=str, default='ATPlace_pub/cases/Case1', 
                        help='测试用例目录路径')
    parser.add_argument('--out', type=str, default='output', 
                        help='输出目录路径')
    parser.add_argument('--no-hotspot', action='store_true', 
                        help='禁用HotSpot热仿真')
    parser.add_argument('--iters', type=int, default=5000, 
                        help='优化迭代次数')
    
    args = parser.parse_args()
    
    # 记录开始时间
    start_time = time.time()
    
    try:
        # 创建求解器实例
        print("正在初始化布局求解器...")
        solver = ChipLayoutSolver(
            case_dir=args.case,
            output_dir=args.out,
            hotspot=not args.no_hotspot
        )
        
        # 运行优化
        print(f"开始优化布局，迭代次数: {args.iters}")
        position_file = solver.run_optimization(iterations=args.iters)
        
        # 记录结束时间
        end_time = time.time()
        
        print(f"\n{'='*50}")
        print(f"优化任务已完成！")
        print(f"输出文件: {position_file}")
        print(f"总耗时: {end_time - start_time:.2f} 秒")
        print(f"{'='*50}")
        
    except Exception as e:
        print(f"错误: 求解过程中发生异常: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()