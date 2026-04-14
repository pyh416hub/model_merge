# TIES-on-3D-Manifold 技术报告

本文档基于仓库 `script/` 下**当前实现**，说明端到端代码流程、关键算法与**时间复杂度**（及简要空间复杂度）。入口 CLI 为 `python -m script.run_merge`，示例流水线为 `script/example.sh`。

> **公式显示**：以下行内公式用 `$...$`、独立公式用 `$$...$$`（GitHub / VS Code + Markdown Math 等常见可识别）。若你的环境仍不渲染，同一式子在括号内附有文字说明。

---

## 1. 目标与总体结构

**目标**：在共享 base 模型 $W_0$ 与多个 expert 模型 $W_i$ 上，对选中的二维浮点权重逐张量计算任务向量 $\Delta_i = W_i - W_0$，在**联合低维子空间**内对系数做 **TIES 风格**合并，得到合并权重 $W_{\text{merged}} = W_0 + \Delta_{\text{merged}}$（文字：**W_merged = W0 + delta_merged**）。

**子命令**：

| 子命令 | 作用 |
|--------|------|
| `eval-geometry` | 联合奇异值能量、子空间秩 $r$、展平 cosine 等诊断；可选 `--viz-dir` 出图 |
| `extract-deltas` | 将各 expert 的 $\Delta W$ 做**逐张量 SVD 压缩**并写入 `deltas.pt`（支持 resume） |
| `merge` | 在子空间内 TIES 合并，输出 HF 目录或单文件权重；可选 `--delta-bundle` 读 `deltas.pt` |

**核心模块**（`script/`）：

- `config.py`：默认能量阈值、`MergeParams`
- `delta_extract.py`：单 $\Delta$ 的 SVD 压缩 / 重构 / bundle 读写
- `manifold.py`：拼接 $\Delta$、联合左奇异子空间 $U_{\text{sub}}$、系数 $C_i = U_{\text{sub}}^{\top} \Delta_i$（文字：**Ci = U_sub^T × Δi**）
- `ties_manifold.py`：对 $C_i$ 逐元 TIES 合并
- `merge_model.py`：`merge_state_dict_ties_3d`（直读 expert）与 `merge_from_delta_bundle`（读 bundle）
- `eval_geometry.py`：几何统计与可视化用系数
- `run_merge.py`：加载权重、CLI、`hf_export` 写盘
- `progress_util.py`：`tqdm` 封装；`viz_subspace.py`：子空间系数散点图

---

## 2. 数据与超参（与代码一致）

- **逐专家 $\Delta$ 能量**：`DEFAULT_ENERGY_KEEP = 0.95`（`--energy-keep` / `ENERGY_KEEP`），`svd_compress_delta` 中按奇异值平方和 $\sum_j \sigma_j^2$ 的累计比例截断秩（文字：**Frobenius 能量 ~ sigma^2 之和**）。
- **联合子空间秩 $r$**（`MergeParams`）：
  - 默认 `joint_energy_keep = DEFAULT_JOINT_ENERGY_KEEP`（当前 **0.9**），由联合奇异值能量 `_joint_rank_from_energy` 定 $r$；
  - 若 CLI `--subspace-topk-only`，则 `joint_energy_keep=None`，改为 `r = min(topk, U.shape[1])`。
- **TIES 剪枝**：`prune_threshold`（默认 `1e-4`）。
- **参数筛选**：默认 `DEFAULT_PARAM_REGEX = .*\.(weight)$`，仅二维浮点权重；`--max-keys` 截断列表长度。

---

## 3. 代码流程详解

### 3.1 权重加载（`run_merge.py`）

- 目录优先：`model.safetensors.index.json` 分片 → 单文件 `model.safetensors` → `pytorch_model.bin` → 否则 `transformers` 整模加载（`load_hf_state_dict`）。
- `eval-geometry` 路径对浮点张量做 **float32 统一**（`_state_dict_float32_for_eval`），避免 dtype 不一致导致候选键为空。
- **候选键**：`merge_model._candidate_merge_keys` — base 与所有 expert **键名交集**，且同 **shape**、均为 **2D 浮点**（不要求 dtype 完全一致）。

### 3.2 `extract-deltas`（`cmd_extract` → `delta_extract`）

1. 加载 `base_sd`、各 `expert_sds`。
2. `keys = filter_param_keys(candidates, param_regex, target_keys)`，可选 `[:max_keys]`。
3. `merge_extract_payload_with_resume`：若存在旧 `deltas.pt` 且 meta 与当前 **base/experts/energy_keep/compute_dtype/param_regex/target_keys/max_keys** 一致，则**按 key 复用**已缓存 SVD；否则对该 key 调用 `build_compressed_deltas_for_key`。
4. 对每个 `key`、每个 expert：`delta = Wi - W0`，`svd_compress_delta` → `compressed_delta_to_serializable`（U/S/Vh 等转 CPU 可序列化）。
5. `save_delta_bundle`：`torch.save` 写 `payload`（含 `meta` 与 `keys` 字典）；**写盘无进度条**，大文件在 NAS 上可能长时间无输出。

### 3.3 `merge`（`cmd_merge` → `merge_model`）

**路径 A：`--delta-bundle`（`merge_from_delta_bundle`）**

1. 加载 `base_sd` 与 `bundle`。
2. 对 bundle 中每个参数名：`reconstructed_list_from_compressed` 得到各 expert 的 $\Delta_i$。
3. `lift_to_common_subspace(deltas, ...)`（见下）。
4. `ties_merge_coefficient_mats(coeff_list, prune_threshold)`。
5. `delta_merged = U_sub @ C_merged`，`merged[key] = W0 + delta_merged`，cast 回 base 的 dtype/device。

**路径 B：直读 `--experts`（`merge_state_dict_ties_3d`）**

1. 对每个 `key`：算 $\Delta_i$；若未 `--no-per-delta-svd`，则先 `svd_compress_delta` + `reconstruct_delta` 再进入联合子空间。
2. 之后与路径 A 相同：`lift` → TIES → 写回。

**写出**：`--layout hf` 时 `hf_export.export_hf_model_directory` 复制 base 非权重文件并写 `model.safetensors`；`weights` 时单文件 `safetensors`/`pt`。

---

## 3.X 整体算法 Pipeline（端到端）

下面给出与当前代码一致的端到端计算流水线，按 `eval-geometry` / `extract-deltas` / `merge` 三步组织，便于你直接放入报告作为总体算法流程（可当作文字版伪代码）。

### 3.X.1 共同输入与候选参数选择

1. 输入：`BASE`（base 模型）、`EXPERTS`（多个 expert 模型）。
2. 参数集合选择（在 `run_merge.py`/`merge_model.py` 中完成）：
   - 取 base 与所有 expert state_dict 的 **键名交集**；
   - 过滤为 **二维浮点张量**（`*.weight` 等）；
   - 再用 `--param-regex` / `--target-keys` / `--max-keys` 限制集合。

### 3.X.2 可选诊断：`eval-geometry`

对每个候选 `key`：

1. 构造 `deltas = [Δ_i = W_i(key) - W_0(key)]`。
2. 计算联合子空间与子空间秩 $r$（`left_singular_vectors_values` + `resolved_subspace_rank`）。
3. 输出几何统计与可选可视化图（`--viz-dir`）。

### 3.X.3 抽取并压缩：`extract-deltas`

对每个候选 `key` 与每个 expert：

1. 计算 `Δ_i = W_i(key) - W_0(key)`。
2. 对每个 `Δ_i` 做能量阈值 SVD 压缩：`svd_compress_delta(Δ_i, energy_keep=ENERGY_KEEP)`。
3. 保存压缩结果（`U/S/Vh/rank/shape`），打包写入 `deltas.pt`（带 meta 以支持 resume）。

### 3.X.4 合并权重：`merge`

对每个候选 `key`（或 bundle 中的 key）：

1. 获取各 expert 的 `Δ_i`：
   - `--delta-bundle`：从 `deltas.pt` 重构 `Δ_i`；
   - 否则：在线计算 `Δ_i = W_i - W_0`，可选 per-Δ SVD 压缩重构。
2. 计算公共子空间与系数：
   - 拼接 `delta_stack = [Δ_1 | ... | Δ_k]`（按列拼接）；
   - 求联合左奇异向量与奇异值，按 `--joint-energy-keep` 或 `--topk` 确定秩 $r$；
   - 得到 `U_sub` 与系数矩阵 $C_i = U_{sub}^{\\top} \\Delta_i$（代码中用 `U_sub.T @ dwc` 实现）。
3. 在系数矩阵上做 TIES 合并：
   - `C_merged = ties_merge_coefficient_mats([C_1,...,C_k], prune_threshold)`。
4. 反投影回权重空间：
   - `Δ_merged = U_sub @ C_merged`；
   - `W_merged(key) = W_0(key) + Δ_merged`。
5. 写出合并结果（`--layout hf` 或 `--layout weights`）。

### 3.4 联合子空间（`manifold.py` — `lift_to_common_subspace`）

1. `mats`：各 $\Delta_i$ 转为 `dtype_compute`（通常 float32）。
2. `delta_stack = cat(mats, dim=1)`，形状为 $d \times (k h)$：单张 $\Delta$ 为 $d \times h$，$k$ 为 expert 数，$n = k h$ 为拼接列数（文字：**d-by-(k*h)**）。
3. **`left_singular_vectors_values(delta_stack)`**（当前实现，避免完整 `svd` 生成过大 `Vh` 以省显存）：
   - 若行数 $m \le$ 列数 $n$：$G = A A^{\top}$（$m \times m$），`eigh(G)`，奇异值 $S = \sqrt{\lambda}$（降序重排），得左奇异向量 $U$。
   - 若 $m > n$：对 $A^{\top} A$ 做 `eigh`，再得到 $U$（实现中处理近零奇异值）。
   - CUDA 失败时回退 CPU（与 `svd_economy` 类似策略）。
4. `resolved_subspace_rank(U, S, topk_singular, joint_energy_keep)` 得 $r$，`U_sub = U[:, :r]`。
5. 对每个 expert：`coeff_list.append(U_sub.T @ Δ_i)`，形状 $(r, h)$。

**说明**：`delta_extract.svd_compress_delta` 仍使用 `torch.linalg.svd`（需完整 U,S,Vh）；**联合**步骤使用 `left_singular_vectors_values`，不求 $Vh$。

### 3.5 TIES（`ties_manifold.py`）

张量 `stacked` 形状为 $k \times r \times h$（文字：**k 个 expert，每个系数块 r×h**），对每个坐标 $(i,j)$：

- 幅值低于 `prune_threshold` 则置零；
- 否则按正负号多数决得 `sign`，对同号项按绝对值归一加权，写入 `merged[i,j]`。

复杂度：$\Theta(k r h)$（Python 双层循环）。

### 3.6 `eval-geometry`（`eval_geometry.py`）

- `layer_geometry_with_coeffs`：一次联合分解（`left_singular_vectors_values`）+ 能量统计 + 可选散点图（**每列**系数为 $r$ 维空间中的一个点）。

### 3.7 示例脚本（`example.sh`）

- 全流程：`eval` → `extract` → `merge`；`SKIP_*`、`MERGE_USE_BUNDLE=1`、`SUBSPACE_TOPK_ONLY=1`、`VIZ_DIR`、`DEVICE=cpu`、`CUDA_VISIBLE_DEVICES` 等见脚本头部注释。

---

## 4. 时间复杂度分析

**记号**（单张权重张量）：

- $d, h$：$\Delta W$ 的行、列；
- $k$：expert 个数；$n = k h$：拼接后列数；
- $L$：参与 merge/extract 的**参数张量个数**（例如 Qwen2.5-7B 常见约 $28 \times 7 + 2 = 198$ 个 `*.weight`）；
- $r$：联合子空间秩，$r \le \min(d, n)$。

### 4.1 单层、单张 `weight`（merge 内层循环一次）

**（1）直读 expert 且开启 per-delta 压缩**

每个 expert 一次 `svd_compress_delta`：对 $d \times h$ 经济型 SVD，量级常记为 $\tilde{O}(k \cdot d h \cdot \min(d,h))$（文字：**约 k × SVD(d,h)**）。

**（2）联合子空间（`left_singular_vectors_values`）**

- 若 $d \le n$（常见）：
  - $G = A A^{\top}$：$\Theta(d^2 n) = \Theta(d^2 k h)$；
  - `eigh` 于 $d \times d$：$\Theta(d^3)$。
- 若 $d > n$：
  - $\Theta(n^3 + d n^2) = \Theta((k h)^3 + d (k h)^2)$。

**（3）系数与还原**

- $k$ 次矩阵乘 $(r \times d)(d \times h)$：$\Theta(k r d h)$；
- `U_sub @ C_merged`：$\Theta(d r h)$。

**（4）TIES**：$\Theta(k r h)$。

**单层主导项（直读 + per-delta SVD，且 $d \le n$）**：

$$
\max\bigl( k\,d\,h\,\min(d,h),\; d^3,\; d^2 k h,\; k r d h \bigr)
$$

**bundle 路径**：省去 (1) 的在线 per-delta SVD，但 (2)(3)(4) 仍在；(2)(3) 常仍是主项。

### 4.2 全流程渐近阶

$$
O\!\left(
L \cdot \bigl(
\underbrace{k\,d\,h\,\min(d,h)}_{\text{per-}\Delta\text{ SVD（若开）}}
+
\underbrace{\max(d^3,\, d^2 k h)\ \text{或}\ (k h)^3 + d(k h)^2}_{\text{联合 }U,S}
+
\underbrace{k r d h}_{\text{投影系数}}
+
\underbrace{k r h}_{\text{TIES}}
+
\underbrace{d r h}_{\text{反投影}}
\bigr)
\right)
$$

**说明**：

- $r$ 随 `joint_energy_keep` 增大而增大时，$k r d h$ 会显著变重。
- `extract` 另含大文件 `torch.save`（I/O 时间长，但不改变上式渐近阶）。

### 4.3 空间复杂度（量级）

- 拼接矩阵 $A$：$\Theta(d n) = \Theta(d k h)$；
- $d \le n$ 时 Gram $G$：$\Theta(d^2)$；
- $U_{\text{sub}}$、各 $\Delta_i$、中间乘法峰值与 $d,r,h,k$ 同阶；$r$ 大时易 OOM。

---

## 5. 与「进度条一层」的对应关系

`tqdm` 的 **1 step = 1 个 state_dict key**（满足 regex 的二维 `weight`），不是「1 个 Transformer layer」。全量 Qwen2.5-7B 常见 **198** 步 $\approx$ 28 层 $\times$ 7 个线性权重 + `embed` + `lm_head`。

---

## 6. 推荐运行方式（与实现匹配）

- **全量 + merge 用 bundle**：先 `extract`，再 `MERGE_USE_BUNDLE=1` 或 `--merge-only --merge-from-bundle`。
- **固定低维子空间**：`SUBSPACE_TOPK_ONLY=1 TOPK=3`。
- **逐 $\Delta$ 与联合均为 0.95 能量**：`ENERGY_KEEP=0.95 JOINT_ENERGY_KEEP=0.95`（$r$ 变大，merge 更慢、更占显存）。

---

## 7. 版本说明

以 `script/manifold.py` 中 **`left_singular_vectors_values` 用于联合子空间**、`merge_model.py` **disk/bundle 双路径**、`config.py` **`DEFAULT_JOINT_ENERGY_KEEP=0.9`** 为准；实现变更时请同步更新第 2、3、4 节。
