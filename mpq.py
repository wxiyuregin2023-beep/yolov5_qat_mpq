from typing import List, Tuple, Dict
import pulp
import numpy as np
import torch
import torch.nn.functional as func
from torch import Tensor, nn
from torch.utils.data import DataLoader

from models.modules.quant_blocks import QuantConv
from models.yolo import DetectionModel


def capture_layer_inputs(model: DetectionModel, input_data: Tensor) -> dict:
    """
    捕获目标模块 (QuantConv) 的全精度输入特征图
    """
    inputs_dict = {}
    hooks = []

    # 修改1：将目标层从单个 QuantConv2d 提升为整个 QuantConv 模块
    quantizable_blocks = [(n, m) for (n, m) in model.named_modules() if isinstance(m, QuantConv)]

    def get_activation(name):
        def hook(module: nn.Module, input_tensor: torch.Tensor, output_tensor: Tensor):
            inputs_dict[name] = input_tensor[0].detach()
        return hook

    for name, layer in quantizable_blocks:
        handle = layer.register_forward_hook(get_activation(name))
        hooks.append(handle)

    with torch.inference_mode():
        model(input_data)

    for handle in hooks:
        handle.remove()

    return inputs_dict

@torch.inference_mode()
def build_error_and_cost_matrices2(model: DetectionModel, calibration_dataloader: DataLoader, candidate_w_bits: List[int], candidate_a_bits: List[int], quantizable_blocks, bw_baseline: dict):
    num_layers = len(quantizable_blocks)
    num_w_bits = len(candidate_w_bits)
    num_a_bits = len(candidate_a_bits)

    error_matrix = np.zeros((num_layers, num_w_bits, num_a_bits))
    cost_matrix = np.zeros((num_layers, num_w_bits, num_a_bits))

    calib_data = next(iter(calibration_dataloader))[0][:8, ..., ..., ...].cuda()
    calib_data = torch.cat([t[0] for (i, t) in enumerate(iter(calibration_dataloader)) if i < 3], dim=0).cuda()
    inputs_dict = capture_layer_inputs(model, calib_data)

    max_w_bit = max(candidate_w_bits)
    max_a_bit = max(candidate_a_bits)
    for _, layer in quantizable_blocks:
        layer.set_bw(max_w_bit, max_a_bit)

    baseline_outputs = model(calib_data)
    if isinstance(baseline_outputs, (list, tuple)):
        baseline_outputs = [out.detach() for out in baseline_outputs]
    else:
        baseline_outputs = [baseline_outputs.detach()]

    # 预先计算并缓存所有量化模块的MACs，以支持下游成本的交叉推算
    macs_list = []
    for l, (name, layer) in enumerate(quantizable_blocks):
        conv = layer.conv
        c_in = conv.in_channels
        k_h, k_w = conv.kernel_size if isinstance(conv.kernel_size, tuple) else (conv.kernel_size, conv.kernel_size)
        groups = conv.groups

        local_input = inputs_dict[name].cuda()
        out_fp32 = func.conv2d(
            input=local_input, weight=conv.weight, bias=conv.bias,
            stride=conv.stride, padding=conv.padding, groups=conv.groups, dilation=conv.dilation
        )
        _, c_out, h_out, w_out = out_fp32.shape
        macs = (c_out * c_in // groups) * k_h * k_w * h_out * w_out
        macs_list.append(macs)

    w_base = bw_baseline['w']
    a_base = bw_baseline['a']

    for l, (name, layer) in enumerate(quantizable_blocks):
        assert isinstance(layer, QuantConv)
        current_macs = macs_list[l]

        # 提取下游模块的计算量级，针对网络的最后一层作置零处理
        downstream_macs = macs_list[l + 1] if l < num_layers - 1 else 0

        for w_idx, w_bit in enumerate(candidate_w_bits):
            for a_idx, a_bit in enumerate(candidate_a_bits):

                layer.set_bw(w_bit, a_bit)

                quant_outputs = model(calib_data)
                if not isinstance(quant_outputs, (list, tuple)):
                    quant_outputs = [quant_outputs]

                global_mse = 0.0
                for b_out, q_out in zip(baseline_outputs, quant_outputs):
                    global_mse += torch.mean((b_out - q_out) ** 2).item()

                error_matrix[l, w_idx, a_idx] = global_mse

                # 执行一阶解耦，计算独立的权重成本、激活成本与基准常量修正项
                cost_w = current_macs * w_bit * a_base
                cost_a = downstream_macs * w_base * a_bit
                constant_term = current_macs * w_base * a_base

                # 叠加线性化变量构成当前模块的解耦约束代价
                cost_matrix[l, w_idx, a_idx] = cost_w + cost_a - constant_term

        layer.set_bw(max_w_bit, max_a_bit)

    del inputs_dict, baseline_outputs
    # torch.cuda.empty_cache()

    return error_matrix, cost_matrix

@torch.inference_mode()
def build_error_and_cost_matrices1(model: DetectionModel, calibration_dataloader: DataLoader, candidate_w_bits: List[int], candidate_a_bits: List[int], quantizable_blocks):
    num_layers = len(quantizable_blocks)
    num_w_bits = len(candidate_w_bits)
    num_a_bits = len(candidate_a_bits)

    # 3D 矩阵: [层数, 权重候选数, 激活候选数]
    error_matrix = np.zeros((num_layers, num_w_bits, num_a_bits))
    cost_matrix = np.zeros((num_layers, num_w_bits, num_a_bits))

    calib_data = next(iter(calibration_dataloader))[0][:8, ..., ..., ...].cuda()
    # calib_data = torch.cat([t[0] for (i, t) in enumerate(iter(calibration_dataloader)) if i < 3], dim=0).cuda()
    inputs_dict = capture_layer_inputs(model, calib_data)

    for k in inputs_dict.keys():
        inputs_dict[k] = inputs_dict[k].cuda()

    for l, (name, layer) in enumerate(quantizable_blocks):
        assert isinstance(layer, QuantConv)
        conv, act = layer.conv, layer.act

        # 获取该模块在最高精度（或 FP32）下的基准激活值输出
        out_fp32 = func.conv2d(
            input=inputs_dict[name].value, weight=conv.weight, bias=conv.bias,
            stride=conv.stride, padding=conv.padding, groups=conv.groups, dilation=conv.dilation
        )
        out_fp32 = func.silu(out_fp32, False)

        # 提取计算 MACs 所需的维度信息
        # 直接使用 out_fp32 的形状获取 H_out 和 W_out，这隐式地包含了 padding 和 stride 的影响
        _, c_out, h_out, w_out = out_fp32.shape
        c_in = conv.in_channels

        # 处理可能的元组或单整数形式的 kernel_size
        k_h, k_w = conv.kernel_size if isinstance(conv.kernel_size, tuple) else (conv.kernel_size, conv.kernel_size)
        groups = conv.groups

        # 计算该卷积层的乘加操作（MACs）总数
        # 此公式统一覆盖了 3x3(p=1,s=1), 1x1(p=0,s=1), 6x6(p=2,s=2) 等所有卷积配置
        macs = (c_out * c_in // groups) * k_h * k_w * h_out * w_out

        for w_idx, w_bit in enumerate(candidate_w_bits):
            for a_idx, a_bit in enumerate(candidate_a_bits):

                # 独立设置权重和激活值的位宽
                layer.set_bw(w_bit, a_bit)

                # 计算当前 bit 位宽下的模块局部输出
                out_quant = layer(inputs_dict[name]).value

                # 基于整个QuantConv模块的输出激活值计算归一化均方误差 (Normalized L2 Error)
                # 计算量化误差的能量与全精度输出特征图能量的比值
                quant_error_energy = torch.sum((out_fp32 - out_quant) ** 2)
                fp32_signal_energy = torch.sum(out_fp32 ** 2) + 1e-8 # 加上极小值防止除零

                normalized_mse = (quant_error_energy / fp32_signal_energy).item()
                error_matrix[l, w_idx, a_idx] = normalized_mse

                # FPGA 计算资源成本：硬件中乘法器的资源消耗正比于输入位宽的乘积 (w_bit * a_bit)
                # compute_cost = macs * w_bit * a_bit
                compute_cost = 1
                cost_matrix[l, w_idx, a_idx] = compute_cost
                print('Layer: %s, w_bits: %d, a_bits: %d ---> normalized_mse: %10f, compute_cost: %d' % (
                    name, w_bit, a_bit, normalized_mse, compute_cost
                ))

    del inputs_dict
    return error_matrix, cost_matrix


@torch.inference_mode()
def build_error_and_cost_matrices(model: DetectionModel, calibration_dataloader: DataLoader, candidate_w_bits: List[int], candidate_a_bits: List[int], quantizable_blocks, bw_baseline: dict):
    num_layers = len(quantizable_blocks)
    num_w_bits = len(candidate_w_bits)
    num_a_bits = len(candidate_a_bits)

    # 3D 矩阵: [层数, 权重候选数, 激活候选数]
    error_matrix = np.zeros((num_layers, num_w_bits, num_a_bits))
    cost_matrix = np.zeros((num_layers, num_w_bits, num_a_bits))

    calib_data = next(iter(calibration_dataloader))[0].cuda()
    # calib_data = torch.cat([t[0] for (i, t) in enumerate(iter(calibration_dataloader)) if i < 3], dim=0).cuda()

    # 提取局部输入以计算 MACs 维度参数
    inputs_dict = capture_layer_inputs(model, calib_data)

    # 将所有量化层初始化为最高可用位宽，建立全精度基准环境
    max_w_bit = max(candidate_w_bits)
    max_a_bit = max(candidate_a_bits)
    for _, layer in quantizable_blocks:
        layer.set_bw(max_w_bit, max_a_bit)

    # 捕获全局最高精度下的网络基准输出
    baseline_outputs = model(calib_data)
    # 兼容 YOLOv5 可能输出包含多个检测头特征图的列表或元组
    if isinstance(baseline_outputs, (list, tuple)):
        baseline_outputs = [out.detach() for out in baseline_outputs]
    else:
        baseline_outputs = [baseline_outputs.detach()]

    for l, (name, layer) in enumerate(quantizable_blocks):
        assert isinstance(layer, QuantConv)
        conv = layer.conv

        # 获取计算 MACs 所需的卷积层参数
        c_in = conv.in_channels
        k_h, k_w = conv.kernel_size if isinstance(conv.kernel_size, tuple) else (conv.kernel_size, conv.kernel_size)
        groups = conv.groups

        # 执行一次局部推断以获取精确的输出特征图分辨率
        local_input = inputs_dict[name].cuda()
        out_fp32 = func.conv2d(
            input=local_input.value, weight=conv.weight, bias=conv.bias,
            stride=conv.stride, padding=conv.padding, groups=conv.groups, dilation=conv.dilation
        )
        _, c_out, h_out, w_out = out_fp32.shape
        macs = (c_out * c_in // groups) * k_h * k_w * h_out * w_out

        for w_idx, w_bit in enumerate(candidate_w_bits):
            for a_idx, a_bit in enumerate(candidate_a_bits):

                # 仅将当前层设置为待测位宽配置
                layer.set_bw(w_bit, a_bit)

                # 运行包含单个量化层的全局前向传播
                quant_outputs = model(calib_data)
                if not isinstance(quant_outputs, (list, tuple)):
                    quant_outputs = [quant_outputs]

                # 聚合多个检测头输出特征图的全局均方误差
                global_mse = 0.0
                for b_out, q_out in zip(baseline_outputs, quant_outputs):
                    global_mse += torch.mean((b_out - q_out) ** 2).item()

                error_matrix[l, w_idx, a_idx] = global_mse

                # FPGA 计算资源成本保持正比于 (w_bit * a_bit)
                compute_cost = macs * w_bit * a_bit
                cost_matrix[l, w_idx, a_idx] = compute_cost
                print('Layer: %s, w_bits: %d, a_bits: %d ---> global_mse: %10.8f, compute_cost: %d' % (
                    name, w_bit, a_bit, global_mse, compute_cost
                ))

        # 测试完毕后，将该层恢复至最高位宽，避免交叉污染后续层的敏感度测试
        layer.set_bw(max_w_bit, max_a_bit)

    del inputs_dict, baseline_outputs
    # torch.cuda.empty_cache()

    return error_matrix, cost_matrix


def solve_ilp_bitwidth(error_matrix, cost_matrix, candidate_w_bits: List[int], candidate_a_bits: List[int], bw_baseline: dict):
    """
    error_matrix / cost_matrix: [num_layers, num_w_bits, num_a_bits]
    candidate_w_bits / candidate_a_bits: 权重/激活的候选位宽
    bw_baseline: 固定精度模型的基线位宽，混合精度模型的成本不得超过该位宽下的固定精度模型
    返回: 一个列表，每个元素为一个元组 (最佳权重位宽, 最佳激活位宽)
    """
    num_layers, num_w_bits, num_a_bits = error_matrix.shape

    prob = pulp.LpProblem("Mixed_Precision_Allocation_W_A", pulp.LpMinimize)

    # 定义 3D 决策变量 x[l][w][a]
    x = pulp.LpVariable.dicts("x", (range(num_layers), range(num_w_bits), range(num_a_bits)), cat=pulp.LpBinary)

    # 目标函数：最小化组合误差总和
    prob += pulp.lpSum(
        x[l][w][a] * error_matrix[l][w][a] for l in range(num_layers) for w in range(num_w_bits) for a in range(num_a_bits)
    )

    # 约束1：每一层有且只能选择一对 (权重位宽, 激活位宽)
    for l in range(num_layers):
        prob += pulp.lpSum(x[l][w][a] for w in range(num_w_bits) for a in range(num_a_bits)) == 1

    # 约束2：总成本不超过预算（预算取决于基线模型）
    target_budget = np.sum(cost_matrix, 0)[candidate_w_bits.index(bw_baseline['w']), candidate_a_bits.index(bw_baseline['a'])]
    prob += pulp.lpSum(
        x[l][w][a] * cost_matrix[l][w][a] for l in range(num_layers) for w in range(num_w_bits) for a in range(num_a_bits)
    ) <= target_budget

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    # 解析 ILP 结果
    optimal_bit_pairs = []
    if pulp.LpStatus[prob.status] == 'Optimal':
        for l in range(num_layers):
            for w in range(num_w_bits):
                for a in range(num_a_bits):
                    if pulp.value(x[l][w][a]) == 1.0:
                        optimal_bit_pairs.append((candidate_w_bits[w], candidate_a_bits[a]))
                        break
    else:
        raise ValueError("No optimal solution found. Check if target_budget is too strict.")

    return optimal_bit_pairs


def bw_dist(model: DetectionModel, calibration_dataloader: DataLoader, candidate_w_bits: List[int], candidate_a_bits: List[int], bw_baseline: dict):
    quantizable_blocks = [(n, m) for (n, m) in model.named_modules() if type(m).__name__ == 'QuantConv']

    # 1. 测算双精度维度的误差与成本矩阵
    error_matrix, cost_matrix = build_error_and_cost_matrices(model, calibration_dataloader, candidate_w_bits, candidate_a_bits, quantizable_blocks, bw_baseline)

    # 2. 调用 ILP 求解器获得最佳 (权重, 激活) 位宽对
    optimal_bit_pairs = solve_ilp_bitwidth(error_matrix, cost_matrix, candidate_w_bits, candidate_a_bits, bw_baseline)

    # 3. 部署求解结果到模型中
    for l, (name, layer) in enumerate(quantizable_blocks):
        w_bit, a_bit = optimal_bit_pairs[l]
        layer.set_bw(w_bit, a_bit)
        print('Layer: %s --> w_bits: %d, a_bits: %d' % (name, w_bit, a_bit))
