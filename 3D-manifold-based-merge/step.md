## TIES-on-3D-Manifold 实现步骤说明

面向工程落地的分步实现方案，仅针对 “改进方案 1：TIES-on-3D-Manifold”。

---

## 0. 工程目标与接口设计

**目标**：实现一个可复用的 Python 模块（建议基于 PyTorch），支持：

- 输入：基础模型权重 `W0`，若干 RL 后模型权重 `Wi`（或对应的增量 `ΔWi`），以及待合并层的名字/索引。
- 过程：对指定层的 `ΔWi` 构建公共 3D 流形，在 3D 空间内执行 TIES 风格的符号选举 + 冗余剪枝 + 投票合并，再反投影回原空间。
- 输出：合并后的新模型权重 `W_final`，或对应的 `ΔW_merged`。

**建议对外暴露的核心接口：**

```python
def ties_on_3d_manifold(
    base_model,
    rl_models,
    target_layers,
    *,
    topk_singular=3,
    prune_threshold=1e-4,
    device="cuda",
):
    """
    在公共 3D 流形上对若干 RL 更新执行 TIES 合并，并返回新模型。
    """
```

---

## 1. 数据与增量提取

**Step 1.1：确定合并粒度和层列表**

- 决定以 “哪种参数粒度” 做合并：
  - 推荐：以 Transformer 层中若干关键矩阵为单位（如 `q_proj.weight`, `k_proj.weight`, `v_proj.weight`, `o_proj.weight`, `gate_proj.weight`, `up_proj.weight`, `down_proj.weight` 等）。
- 生成 `target_layers` 列表（可以是 `[(layer_idx, param_name), ...]`）。

**Step 1.2：加载基础模型和 RL 模型**

- 约束：基础模型 `base_model` 与各 RL 模型 `rl_models[i]` 结构完全一致。
- 统一将模型加载到同一设备（CPU/GPU），避免重复拷贝。

**Step 1.3：计算参数增量 ΔWi，并在保存时做 SVD 压缩**

- 对于每个目标层 `(layer_idx, param_name)`：
  - 对每个 RL 模型 `M_i`：
    - 取出该层参数 `W_i` 和基础模型相应参数 `W0`。
    - 计算 `ΔWi = W_i - W0`。
    - 对 `ΔWi` 做一次 SVD 分解：

```python
U, S, Vh = torch.linalg.svd(delta_W, full_matrices=False)
```

    - 根据奇异值能量累计占比选择最小秩 `r`，满足：

```python
energy = torch.cumsum(S ** 2, dim=0) / torch.sum(S ** 2)
r = int(torch.searchsorted(energy, 0.95).item()) + 1
```

    - 仅保留前 `r` 个奇异分量，保存压缩表示，而不是直接保存完整 `ΔWi`。

- 存储结构建议：

```python
delta_dict[(layer_idx, param_name)] = [
    {
        "U": U[:, :r],                 # (d, r)
        "S": S[:r],                    # (r,)
        "Vh": Vh[:r, :],               # (r, h)
        "rank": r,
        "energy_keep": 0.95,
    }
    for each model
]
```

- 若后续需要恢复近似增量矩阵，可使用：

```python
delta_W_approx = U_r @ torch.diag(S_r) @ Vh_r
```

注意：

- 如果某些矩阵不是严格方阵（例如 `d×h`），仍然可以直接按原形状做 SVD，不要求必须是 `d×d`。
- 这一步的目的不是做最终公共流形，而是先做单模型、单层的低秩压缩，减少存储与后续计算开销。
- 后续第 2 步构建公共子空间时，可以基于这些压缩后的近似增量矩阵继续做联合 SVD。

---

## 2. 公共 3D 流形构建模块

**Step 2.1：实现基础函数 `lift_to_common_3d_manifold`**

- 基于 `idea.md` 中的示例代码，封装成可复用模块：

```python
def lift_to_common_3d_manifold(delta_W_list, topk_singular=3):
    """
    输入：delta_W_list = [ΔW1, ΔW2, ..., ΔWk]，每个为 (d, h) 张量
    输出：
        delta_manifold_list: [ΔW1_manifold, ..., ΔWk_manifold]
        U3: 公共 3D 基，形状 (d, topk_singular)
    """
    # 1. 按列拼接
    delta_stack = torch.cat(delta_W_list, dim=1)  # (d, h*k)

    # 2. 联合 SVD
    U, S, Vt = torch.linalg.svd(delta_stack, full_matrices=False)
    U3 = U[:, :topk_singular]  # (d, 3)

    # 3. 投影到 3D 流形
    delta_manifold_list = []
    for dw in delta_W_list:
        dw_3d = U3 @ (U3.T @ dw)
        delta_manifold_list.append(dw_3d)

    return delta_manifold_list, U3
```

**Step 2.2：数值与内存注意事项**

- 对于特别大的矩阵（例如 `d=4096`，`h=4096`，`k` 较大）：
  - 可以先选取 “RL 更新显著的子矩阵” 或对 `ΔWi` 做低秩近似（如各自截断 SVD 后再联合）。
  - 或按行/列分块构建多个子流形，做分块合并后再聚合（属进阶优化，可后续再做）。
- 初版实现可以先直接使用全矩阵 SVD，在较小模型或少层上验证正确性。

---

## 3. TIES-on-3D 流形合并逻辑

这一部分对应 `idea.md` 的 3.2.2 中的 Step 2 + Step 3，在 3D 空间内做“符号选举 + 冗余剪枝 + 投票合并”，然后反投影。

**Step 3.1：在 3D 空间中表示 ΔWi**

- 对每个 `ΔWi^manifold`：
  - 可以保留为矩阵形式直接在 3D 子空间中操作。
  - 或者进一步用 `U3.T @ ΔWi` 得到 3×h 的系数矩阵 `Ci`，在 `Ci` 上做 TIES 操作，最后再还原。
- 更推荐第二种：在 `Ci`（3×h）上执行 TIES，算子更小、更快。

**Step 3.2：实现符号选举 / 冗余剪枝 / 投票合并**

以 `Ci`（形状 3×h）为例，对每个位置 `(p, q)`（p∈{0,1,2}，q∈{0..h-1}）：

1. 收集所有模型在该位置的值：`[C1[p, q], C2[p, q], ..., Ck[p, q]]`。
2. **符号选举**：
   - 统计正值和负值数量：
     - 若正数个数 > 负数个数，目标符号设为 `+1`；
     - 若负数个数 > 正数个数，目标符号设为 `-1`；
     - 若相等，可按绝对值和较大的方向选，或设为 0（中性）。
3. **冗余剪枝**：
   - 对所有绝对值和都很小的维度进行剪枝：
     - 例如若 `max_i |Ci[p, q]| < prune_threshold`，则该位置视为噪声，直接置 0。
4. **投票合并**：
   - 可以采用以下简单加权方案：

```python
def ties_vote_merge(values, sign):
    # values: [v1, ..., vk]
    # sign: +1 or -1
    aligned = [v for v in values if v * sign > 0]  # 与选举符号一致的值
    if not aligned:
        return 0.0
    # 可选：按绝对值加权平均
    weights = torch.tensor([abs(v) for v in aligned])
    weights = weights / (weights.sum() + 1e-8)
    return sign * (weights * torch.tensor([abs(v) for v in aligned])).sum()
```

5. 得到每个 `(p, q)` 的合并值，构成合并后的 `C_merged`（3×h）。

**Step 3.3：从 3D 空间反投影回原层空间**

- 对于每一层：
  - 已有公共基 `U3`（d×3），以及 `C_merged`（3×h）。
  - 构造合并后的增量矩阵：

```python
ΔW_merged = U3 @ C_merged  # (d, 3) @ (3, h) -> (d, h)
```

**Step 3.4：加回基础权重，更新模型参数**

- 对基础模型该层参数 `W0`：

```python
W_final_layer = W0 + ΔW_merged
```

- 将 `W_final_layer` 写回一个新的模型实例 `merged_model` 中。
- 对所有目标层重复上述流程，形成完整的合并模型。

---

## 4. 与现有 TIES 代码的对接（若基于现有库）

如果你已有 TIES-Merging 的实现（例如在 mergekit 或自写版本中）：

1. 找到原始 TIES 中“按参数维度做符号选举和剪枝”的核心函数（一般是对若干模型参数向量进行符号统计与阈值剪枝）。
2. 将原来直接对高维参数 `W` 的操作，替换为对 3D-coeff 矩阵 `Ci` 的操作：
   - 即：原先的输入是 `[W1_flat, W2_flat, ..., Wk_flat]`；
   - 现在改为输入 `[C1_flat, C2_flat, ..., Ck_flat]`，其长度为 `3*h`，维度大幅降低。
3. 保留原有 TIES 的超参数（如剪枝阈值、最小支持数 k_min 等），只是在更小的 3D 空间里执行。
4. 将合并得到的 `C_merged_flat` reshape 回 `C_merged (3×h)`，然后执行上文的反投影步骤。

---

## 5. 评估与可视化集成（最小可行验证）

**Step 5.1：几何指标验证**

- 在实现完成后，先不跑任务评测，只做几何层面的 sanity check：
  - 计算流形前 3 个奇异值占比是否 ≥ 99%。
  - 计算 3D 空间中各 ΔWᵢ 的 `mean_cos` 是否 < 0.3。
  - 比较原空间与 3D 流形空间的点云分布（可用 `idea.md` 中的可视化代码）。

**Step 5.2：功能正确性验证**

- 选取少量 RL 模型（例如 2–3 个），在一小部分层上运行 TIES-on-3D-Manifold：
  - 对比：
    - 原 TIES 合并结果；
    - 仅简单平均（weight average）结果；
    - TIES-on-3D-Manifold 结果。
  - 确认数值上不会出现溢出/NaN，loss 能正常回传。

**Step 5.3：任务级指标验证（对应 idea.md 的第四部分）**

- 将该实现嵌入现有评测 pipeline 中：
  - 用合并后的模型在验证集上跑任务评测（困惑度、指令跟随准确率、BLEU/ROUGE 等）。
  - 对比原 TIES/RAM/RAM+ 的结果，记录性能提升与合并耗时。

---

## 6. 代码结构建议

建议在 `3D-manifold-based-merge` 目录下组织如下结构（可按你项目风格调整）：

- `idea.md`：理论与整体设计文档。
- `step.md`：当前这个实现步骤文档。
- `manifold.py`：公共 3D 流形构建与投影/反投影函数（对应第 2 部分）。
- `ties_on_manifold.py`：TIES-on-3D-Manifold 具体合并逻辑（对应第 3 部分）。
- `eval_geometry.py`：奇异值占比、mean_cos 等几何指标度量与可视化（对应第 5.1、5.2 部分）。
- `run_merge_and_eval.py`：端到端入口脚本，用于跑完整的“合并 + 任务评测”（对应第 5.3 部分）。

---

## 7. 后续可选优化方向

1. **维度自适应**：将 `topk_singular` 从固定 3 扩展为自动选择，使得累计方差占比 ≥ 某阈值（如 99%）。
2. **分块 SVD / 近似 SVD**：在超大模型上使用 randomized SVD 或分块 SVD 降内存和时间开销。
3. **任务自适应剪枝策略**：将冗余剪枝阈值 `prune_threshold` 与任务 loss 或梯度统计结合，做更细粒度的裁剪。
4. **支持 LoRA / DoRA**：当 RL 更新以 LoRA/DoRA 形式存在时，直接在低秩表示上做联合 SVD 和 TIES-on-3D 合并，进一步降低计算量。

