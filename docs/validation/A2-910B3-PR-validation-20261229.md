# A2 910B3 单机 PR 验证结果

日期：2026-12-29  
验证计划：`/data/share_space/g00807065/PRA2Veri/A2-910B3-PR-validation-plan.md`  
本地证据根目录：`/data/share_space/g00807065/PRA2Veri/validation/`  
推送分支：`YujianGuo/vllm-ascend` 的 `codex/a2-910b3-pr-validation-20261229`

> 说明：本次只读复用服务器已有权重和既有验证产物，未下载/补齐缺失权重或分片，未修改任何 PR 源码，未发布 PR 评论、请求评审或通知审阅人。验证期间共享机上的其他服务保持运行；新增的独立容器在完成后清理。

---

## 1. 执行前状态核对

通过 GitHub API 和本地 fetch 重新核对 Open/Draft 分支、base/head SHA 及业务代码。与 12 月 22 日计划版本相比，以下 PR 的 head 已前进或状态变化：

| PR | 计划记录 | 2026-12-29 核对 | 说明 |
| --- | --- | --- | --- |
| #22097 | `741c9590` | `a51c2b7c` | 新增 2 个回归测试提交；本次按新 head 验证 |
| #23139 | `4cef9d51`（计划表） | `4ce8429d`，closed/merged | API 显示已于 2026-12-23 合并；按关闭前 head 复核 |
| #25211 | `1035f530` | `7488c8aa` | merge upstream main 后的新 head；本次按新 head 验证 |
| 其余 23 项 | — | 与计划记录一致 | 无 head 变化 |

所有模糊的 `.github/vllm-main-verified.commit` 已读取；容器镜像的 vLLM 提交与各分支基线不完全一致，纯算子/UT 结果按实际运行镜像标注，整模结论仅在证据充分处给出。

## 2. 环境与权重

### 2.1 硬件与主机

- 主机：8 × Ascend 910B3，单卡 64 GiB HBM，驱动 25.5.1，CANN 9.3.0（容器镜像），主机内存约 1.5 TiB，`/data` 可用约 16 TiB。
- 共享机状态：验证期间存在其他用户/会话任务（NPU0/2 上的 `sr_server.py`、后续的 OmniDiff 进程等均未触碰）；本次算子/单测尽量使用空闲卡 4–7 或 CPU；整模验证仅使用小模型并独占单卡短时段。
- 精度标准：沿用各 PR 已有用例的断言容差；bf16 张量对 CPU 参考的差异以实际最大绝对误差记录。

### 2.2 验证容器（均为本地已缓存镜像）

| 容器 | 镜像 | 关键软件 | 主要用途 |
| --- | --- | --- | --- |
| `pra2veri` | `quay.io/ascend/vllm-ascend:v0.35.0rc1` | torch 2.13.0+cpu, torch_npu 2.13.0.post1+dev20261216, vLLM 0.35.0, Triton 3.6.0 | #19869/#22097/#24380/#26928 等 UT 与真实 NPU 脚本、#26393 基准 |
| `pra2night` | `quay.io/ascend/vllm-ascend:nightly-main` | torch 2.13.0+cpu, torch_npu 2.13.0.post1, vLLM 0.34.0, Triton 3.6.0 | 大多数 Triton/算子 e2e 测试、#23290 小模型、#22097 base 对照 |
| `pra2v32` | `quay.io/ascend/vllm-ascend:v0.32.0rc1` | torch 2.10.0+cpu, torch_npu 2.10.0.post7, vLLM 0.32.0, Triton 3.6.0 | #21450 采样回归（匹配其旧 vLLM API） |
| `pra2omni34` | `quay.io/ascend/vllm-omni:v0.34.0` | torch 2.10.0+cpu, torch_npu 2.10.0.post7, vLLM 0.34.0, vllm_omni 0.34.0+npu | Omni #11931/#12320/#11644 UT |
| `pra2omni` | `quay.io/ascend/vllm-omni:v0.35.0rc1` | torch 2.13.0+cpu, torch_npu 2.13.0.post1, vLLM 0.35.0, vllm_omni 0.35.0rc2.dev29 | Omni #11707 CPU 接口测试 |

被测代码通过 `PYTHONPATH` 指向各 PR head 的独立 checkout（`/tmp/opencode/pra2/prXXXX`、`/tmp/opencode/pra2/omniXXXX`、`/tmp/opencode/pr22097`），未修改镜像内源码。个别 unit 测试因容器 vLLM 与分支基线 API 差异，仅在测试进程注入缺失符号占位（如 #22774 的 `IterationDetails`、#21450 的 `FusedMoE`/`is_pin_memory_available`、#22097 LoRA 测试的 `MambaCopyBuffers`）；这些注入不改变被测 PR 逻辑，也不进入断言路径。

### 2.3 权重库存（只读核实）

| 权重/目录 | 状态 | 说明 |
| --- | --- | --- |
| `/data/codex_pr_validation/pr23290-20261127/qwen3.5-0.8b-with-processor` | 完整本地可读 | 供 #23290 BF16 TP1 验证 |
| `/data/models/MiniCPM-o-4_5` | 完整本地可读（19 GB） | 供 Omni #11644；本次未重新拉起整模 |
| IndexTTS-2.5 模型（`/data/codex_pr_validation/verify12320-20261220/model` 及既有验证目录） | 已有可用权重/资产 | 供 Omni #11931/#12320 既有证据复用 |
| `/data/DeepSeek-V4.1-Flash-w4a8` | **不完整**：根目录 86 个索引分片中仅 3 个有效、缺 83 个；`Eco-Tech` 子目录缺 61 个 | 无法加载完整 V4.1 模型；仅复用既有 `pr25934-followup` 提取的 vision/aligner 权重（970 MB）验证视觉塔 |
| DeepSeek-V4-Flash 0731-W8A8 / Granite Swash 3B / LiquidAI d1-3B | 本地缺失 | 对应整模项标为未验证；仅执行独立算子/UT 或用既有单机证据 |
| Qwen3.5-35B-A3B / Qwen3.5-35B-A3B-w8a8 / Qwen3-VL-32B 等 | 本地已有 | 本次未新增整模任务；V26 A/B 报告作为 #16335/#16336 的既有真实模型证据复用 |

---

## 3. 逐 PR 结果总表

| PR（head / base） | 主类型 | 本次结论 | 关键结果与限制 |
| --- | --- | --- | --- |
| #22097 `a51c2b7c` / `9005a22a` | 修复 MoE 权重接口 | **组件通过** | 35 UT 通过；PR 测试在 base 上 3 failed 复现 `TypeError`；真实 NPU：W8A8 2D EPLB 列表/非量化堆叠/拆分列表/ GMM1+GMM2 消费通过（base 分别 `TypeError`/`AttributeError`）；LoRA 50 UT 通过；未覆盖分布式 EPLB 整链 |
| #19869 `549c94c4` / `ee263a70` | 性能 非连续 KV | **组件/回放通过；性能未获益** | 当前 UT 11 passed；复用 `3edcd621`（运行时相同）NPU 59 项、8 次图回放 max_abs=0；真实模型命中 `factor=2`、`remap_tasks=16`，输出哈希一致；TPOT 中位 28.50→28.74 ms（慢 0.82%），TTFT 221.99→233.71 ms，无收益报告 |
| #23290 `39de40d9` / `5dd3fc0b` | 修复 CPU 权重卸载 | **eager 通过；graph 环境阻塞** | 5 UT 通过；Qwen3.5-0.8B BF16 TP1 eager 0/0.1 GiB 均成功且输出/token_ids 完全一致，日志实际 offload 0.1 GiB，无 FLA 161002；graph 在容器编译期因 `aclnnAddRmsNormBias` 不存在阻塞（CANN/vLLM 版本错配，非 PR 失败） |
| #22774 `e5e839f5` / `c12397a0` | 修复 Granite sink attention | **组件通过；整模未验证** | 290 UT 通过（含测试兼容 shim）；本地无 Granite Swash 3B 权重，未做 HF logprobs 对照 |
| #22368 `f3004169` / `1c9b0ab0` | 修复因果卷积 | **组件通过；原 910B4 未复现** | 当前 UT 4 通过；既有 base/head NPU 对照（bf16/fp16 × bias）均与参考一致，最大误差 0～0.000977；910B3 上 base 未复现原异常，910B4 不可用 |
| #23139 `4ce8429d` / `63c58195` | 修复 MoE 路由（已合并） | **组件通过** | UT 283 passed；真实 NPU probe：`valid` 走 aux stream、`fused_calls=1`、ids/weights exact；`insufficient-group-capacity` 走 main、`fused_calls=0`、ids/weights exact；既有集成 318 UT + 10/8 相关测试通过；缺真实模型长时间流时间线 |
| #26595 `0ad61e77` / `fdc6fdf5` | 性能 结构化输出 | **组件正确性通过；稳态无改善** | 2 e2e/UT 通过（含 grouped replay）；阈值形状（512 masks/4 blocks/ratio=2.0）输出精确一致，稳态中位候选 175.96 us vs 基线 169.40 us（+3.9%，p95 -10.8%），无收益可报；未做真实服务 A/B |
| Omni #11931 `a320a311` / `752ded4a` | 修复 IndexTTS 启动 | **通过（既有 exact-head 证据）** | 当前 UT 2 passed；既有 Dec20/21 exact head 端到端默认配置启动，两阶段 `block_size` 配置均 128，en/zh 音频请求 200、WAV 有效（22.05 kHz 单声道 3.34/3.51 s）；未在本机重跑 910B3 整模（复用既有 910B3 证据） |
| Omni #12320 `e12cd5dc` / `9a6e95f1` | 修复兼性能 IndexTTS 音质/延迟 | **组件级通过；服务级部分** | 当前 UT 8 passed；既有 exact head S2Mel A/B：allow_internal_format=True 700.94 ms vs False 138.37 ms（5.07×），输出 npy 逐位一致；反向顺序 701.05→138.53 ms；e2e 候选服务 en/zh 200、WAV 有效；未在最新 head 重跑整模两臂服务对照 |
| Omni #11644 `023e7541` / `6d88ba7e` | 修复 MiniCPM-o 4.5 | **UT/组件通过；最新 head 整模未重跑** | 当前 head `test_static_shape_decode.py` 7 passed（命中/未捕获/eager/kstep 分支）；既有旧 head 报告已复现 issue 并做真实 capture/replay 文本+音频；PR 提交的 A2 产物（f7afa3ed）含文本+音频 WAV/verification.json；最新 head 未重跑完整文本+音频请求与命中计数 |
| Omni #11707 `c06a80b2` / `6435c044` | 修复视频任务状态 | **通过（CPU 接口）** | 当前 head `test_video_server.py` 341 passed；helpers/lifecycle 42 passed；覆盖 400/500/字符串错误码轮询终止、查询 HTTP 200+failed、内容下载 422 等；无需 NPU |
| #16336 `61adfea9` / `62dd0873` | 算子功能 视觉融合 | **组件通过；整模证据复用** | 当前 15 UT + 10 独立算子 NPU 测试通过（token 1..8160，bf16/fp16，fused/fallback/no_rope；含 8/8/72 门控）；V26 8-PR 联合真实 Qwen3.5-35B-A3B TP2 命中并精度 77.38 vs 77.56、TTFT -38.7%，未隔离单 PR 收益 |
| #16335 `6d9509fb` / `5e3aa19c` | 算子功能 MRoPE | **组件通过；整模证据复用** | 选定 17 passed/10 skipped（inline vs cache 逐位一致、YaRN、三轴/单轴/非连续 positions、core boundary、replay、QSA/joint、gate/unit weight）；V26 8-PR 联合真实模型门控命中；未做独立单 PR 性能隔离 |
| #26154 `47a101c8` / `c8c0106b` | 性能 V4 Flash DSA | **组件通过；整模未验证** | 8 tests passed（int32/int64、fallbacks、contiguous offset view、graph refresh、JIT warmup）；本地无 0731-W8A8 完整权重，TP8/EP/DSpark 整模未跑 |
| #25934 `98267207` / `60c8f284` | 性能 V4.1 视觉 QK | **组件正确；视觉塔无改善** | 当前 UT 9 passed；既有 exact head 证据含 NPU dispatch/fallback/replay 10 passed 及真实提取视觉权重集成（8x8/17x19/32x32 逐位一致 max_abs=0）；vision+aligner 中位 77.43→78.17 ms（+1.0%）、68.31→70.42（+3.1%）、68.83→68.49（-0.5%），报告变慢尺寸 |
| #25835 `a7262d40` / `2b915ffc` | 性能 V4.1 视觉合并 | **组件正确；性能混合** | 7 e2e passed；单卡 paired benchmark（pairs=10, rounds=1，5 组网格）逐位一致；aclgraph merge -11.6%～-31.7%，eager 小图 24x24 +2.0% 回退、大图 -29.1%～-25.7%；aligner aclgraph -4.8%～-10.8%，eager 小图 +0.8%/+1.3%、大图改善；未测峰值内存/整模 |
| #26393 `88b04a2e` / `b7a9c425` | 性能 V4.1 图像片段 | **组件正确；性能改善明显** | 当前 UT 21 passed；单卡 benchmark（bf16/fp16，4 组多图网格，eager/graph_postprocess）输出逐位一致；eager 组装 -65.9%～-72.3%（约 3.0～3.6×），graph_postprocess -67.4%～-68.5%（约 3.0～3.2×）；未测整视觉塔/峰值内存 |
| #25399 `41ee507f` / `cccd7e7f` | 性能 视觉预填充 SWA | **组件通过；服务 JIT 未验证** | 9 e2e passed（block_size 32/64/128 × eager/graph、宽序列 fallback、0/9 tokens fallback）；完整 V4.1 权重缺失，实际调用方 JIT 变体数未统计 |
| #25766 `deadd501` / `6a54f581` | 性能 V4.1 SWA 回放 | **组件通过；整模未验证** | 1 UT + 6 e2e passed（block 32/64/128、连续/跨步 KV、空页、ACLGraph 更新缓存与元数据）；完整模型权重缺失 |
| #25211 `7488c8aa` / `9f9d4a99` | 性能 V4.1 Engram 门控 | **通过（组件/算子）** | 31 passed/1 skipped（A5-only MXFP8 replay）；覆盖共享旋转、逐块旋转、非连续回退、mask、换输入 replay、分支 dispatch；ACL replay 中位 260.957→89.468 us（-65.7%，2.9×）；整模未跑 |
| #27105 `bbbec299` / `fe2b18be` | 性能 V4.1 MRV2 输入 | **组件通过；整模 prepare 未验证** | 3 e2e + 83 UT passed（capacity 32/129/1024、mapping int32/int64、graph replay、count=0 fallback、model_state）；未用真实模型 `prepare` 方法跑变历史/批量/新请求及三输出端到端，图外准备时间未单独测 |
| #24380 `b4f55e94` / `9eccfbff` | 修复共享 UVA | **组件/两卡断开证据通过；整模未验证** | 当前 UT 16 passed；既有 2-rank gloo 断开证据：base 复现映射/发布未清理，修复后 native/linked/mapped/published 均 False；兼容完整 V4.1 权重缺失，未做真实启动 |
| #27323 `624fe2a4` / `d7024638` | 性能 SFA DCP 索引 | **单卡组件通过；多 rank 未验证** | 9 e2e passed（int32/int64 × page 32/128/512、replay、CPU/NPU fallback）；只验证单 rank 槽映射，未做多进程 DCP 一致性 |
| #27240 `2ffc7830` / `96e218c8` | 性能 GLM KPool | **单卡组件通过；多卡未验证** | 6 e2e passed（ratio/size/rank/interleave/cols、graph refresh、fallback buffers）；未做多卡进程对照；官方整模拓扑需多机 |
| #26928 `1284ae05` / `0b2c8e06` | 性能 Mooncake P/D | **本地组件通过；RDMA 未验证** | 377 UT passed（含 conftest fixture）；覆盖 pull worker 请求顺序/地址/ID 复用与打包描述符；无 Mooncake RDMA 真实链路与完成事件验证 |
| #21450 `c3504344` / `c399628f` | 修复 310P 惩罚回退 | **CPU 回归通过；310P 未验证** | v0.32 容器 20 passed（含 uneven draft token 每 token 惩罚映射精确断言）；无 310P 硬件，未做原有无 Triton 310P 硬件验证 |

---

## 4. 关键命令与日志路径

### 4.1 #22097 真实 NPU 与 base 对照

```bash
# PR head 真实 NPU 激活/权重契约；base 对照同样命令替换 PYTHONPATH
docker exec -e ASCEND_RT_VISIBLE_DEVICES=4 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e PYTHONPATH=/tmp/opencode/pr22097 pra2veri bash -lc \
  'source /usr/local/Ascend/ascend-toolkit/set_env.sh; python3 .../validation/pr22097/verify_npu.py'
```

结果（`validation/pr22097/pr_head.log`、`base.log`）：

- PR：`w8a8_eplb_list_npu ok=true max_abs_vs_ref=0.0078125`（NPU bf16）；`unquantized_stacked_npu TypeError=无，返回 MoEWeights`；`unquantized_split_list_npu ok=true`；`unquantized_gmm_consumer_npu ok=true gmm1=[8,256] gmm2=[8,128]`。
- Base：`w8a8_eplb_list_npu` 抛 `TypeError: cannot unpack non-iterable MoEWeights`；`unquantized_split_list_npu` 抛 `AttributeError: 'list' object has no attribute 'shape'`；`unquantized_gmm_consumer_npu` 通过。
- 单测：PR `tests/ut/ops/test_moe_mlp.py` 35 passed（`logs/pr22097/tests_ut_ops_test_moe_mlp.log`）；PR 测试放到 base 源码上 `3 failed, 32 passed`（`pr22097/base_with_pr_tests.log`，复现旧版异常）；`test_lora.py + test_quant_moe.py` 50 passed（`logs/pr22097/tests_ut_lora_test_quant_moe_tests_ut_lora_test_lora.log`）。

### 4.2 主要算子/单测与文本日志索引

所有原始 stdout/stderr 位于 `/data/share_space/g00807065/PRA2Veri/validation/logs/prXXXX/*.log`。常用入口：

- 单测/独立算子：`logs/pr19869/`、`logs/pr21450/`、`logs/pr22368/`、`logs/pr22774/`、`logs/pr23139/`、`logs/pr23290/tests_ut_patch_platform_test_patch_torch_utils.log`、`logs/pr24380/`、`logs/pr25211/`、`logs/pr25399/`、`logs/pr25766/`、`logs/pr25835/`、`logs/pr25934/`、`logs/pr26154/`、`logs/pr26393/`、`logs/pr26595/`、`logs/pr26928/conftest_run.log`、`logs/pr27105/`、`logs/pr27240/`、`logs/pr27323/`。
- #16335 子集：`logs/pr16335/subset.log`（17 passed, 10 skipped, 201 deselected）；#16336：`logs/pr16336/`（15 UT + 10 独立算子 NPU）。
- #23290 e2e：`logs/pr23290/e2e_off0_eager_night.log` 与 `e2e_off01_eager.log` 中最后一行 `PR23290_RESULT ... ok=true`；输出相同 `["\n\n2\n\nWhat is 2 +", "\nI am a 100"]`、token_ids 相同；日志 `Total CPU offloaded parameters: 0.1`；graph 阻塞见 `e2e_off0_graph.log`（`aclnnAddRmsNormBias ... not in libopapi.so`）。
- #23139 stream probe：`logs/pr23139/overlap_probe.log`：`valid aux fused_calls 1 ids/weights exact`、`insufficient-group-capacity main fused_calls 0 ids/weights exact`。
- #25835 / #26393 基准：`logs/pr25835/bench.log`、`logs/pr26393/bench.log`（JSON 配对样本；#26393 3.0–3.6× 组装改善；#25835 大网格改善、小网格 eager 轻微回退）。
- #26595：`logs/pr26595/verify.log`（阈值形状 512 masks / 4 blocks / ratio=2.0 输出精确一致；稳态候选 175.96 us vs 基线 169.40 us；低于阈值 161.78 vs 160.01 us），e2e/UT `logs/pr26595/tests_...log` 2 passed。
- Omni：#11931 `logs/pr11931_ut.log`（2 passed）及既有 `/data/codex_pr_validation/verify11931-20261220/`；#12320 `logs/pr12320_ut.log`（8 passed）及既有 `/data/codex_pr_validation/verify12320-20261220/`（operator A/B `results/`，reverse 在 `indextts-12246-01add9a/results/reverse/`，均为 700.9→138.4/151.0 ms、npy 逐位一致）；#11644 `logs/pr11644_ut.log`（7 passed）及 `/root/PR11644-验证报告.md`、PR 自带 `tests/assets/minicpmo_4_5/pr11644_a2/verification.json`；#11707 `logs/pr11707_video_server.log`（341 passed）与 `logs/pr11707_helpers.log`（42 passed）。
- 复用既有证据：#19869 `/data/share_space/g00807065/profiling/pr19869_20261203.17qucP/`；#22368 `/data/codex_pr_validation/pr22241-20261123/`；#25934 `/data/codex_pr_validation/pr25934-followup-20261215/`；#24380 `/data/codex_pr_validation/pr24368-20261203/`；#16335/#16336 `/data/share_space/g00807065/v26_ab/REPORT.md`。

## 5. 未验证项与下一步建议

1. **补齐缺失权重后再安排整模**：DeepSeek V4.1 Flash（缺 83/86 分片）、DeepSeek V4 Flash 0731-W8A8、Granite Swash 3B、LiquidAI d1-3B。优先顺序：#26154/#25399/#25766/#27105/#24380 的整模启动/请求验证，以及 #16336 在单 PR 隔离下的分辨率/回退/JIT 统计。
2. **#23290 graph 与 #26595 稳态**：在匹配 PR 基线的 vLLM/CANN 镜像中重跑 #23290 的 graph 模式（当前容器缺 `aclnnAddRmsNormBias`）；#26595 需增加配对轮次并做真实服务请求分发确认，当前稳态中位数无改善，不能报告收益。
3. **性能类 PR 补服务级 A/B**：#19869（现有真实模型轻微回退，需确认服务是否持续走 stride 1 或候选路径）、#25934（报告变慢尺寸）、#25835（小网格 eager 轻微回退、峰值内存未测）、#25211/#27105/#27323/#27240/#26928（当前只完成单卡/本地组件；多 rank、RDMA、整模时序仍待补）。
4. **Omni 最新 head 重跑**：#11644 在 `023e7541` 上重跑真实 MiniCPM-o 4.5 文本+音频请求并记录命中/未命中/回放/eager 计数与延迟；#12320 如需服务级结论，在 `e12cd5dc` 上固定权重/参考音频/文本/种子，重新分别启动两组服务做完整合成对照。
5. **#21450 与 #22368 的原平台异常**：分别在 310P 和 910B4 设备上验证原始无 Triton/grouped Conv2D 故障是否复现；本次 A2 910B3 上 #22368 base 未复现。
6. **环境版本差异**：不同 PR 的 `.github/vllm-main-verified.commit` 与本地容器 vLLM 提交存在差异；上述纯算子结果应按实际镜像理解，整模结论需在同版本配套镜像中复核。
