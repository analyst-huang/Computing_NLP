# 如何复核与复现

这些命令在原工程根目录运行，使用 Bash。保留原来的 `.venv` 和本机的 BFCL 代码。模型加载、缓存构造和正式评测有不同的依赖。下面各节可以分别执行，正式评测前需要两份原有模型和验证过的锁。原件校验、独立复算和同一模型上的重新生成是三种不同的检查。

## 直接加载或从补丁恢复

原件为 `models/Qwen3-1.7B`。本轮主模型为 `models/Qwen3-1.7B-MI-WSP`。之前的主模型为 `models/Qwen3-1.7B-WSP`。都按常规 Transformers 检查点读取。切回原模型目录即可撤销。各自的词表、配置和聊天模板完全相同。

```bash
PY=.venv/bin/python
BASE=models/Qwen3-1.7B
MI=models/Qwen3-1.7B-MI-WSP
sha256sum --quiet -c wsp/evidence/original.sha256
sha256sum --quiet -c miwsp/evidence/LOCK.sha256
"$PY" -m miwsp.weights verify miwsp/release/mi "$MI" --base "$BASE"
"$PY" -m miwsp.bitcheck miwsp/release/mi "$MI" --base "$BASE"
"$PY" -m miwsp.coordinates
```

要重建一次，用一个不存在的目标。短补丁解压后也可直接运行，解压包里的英文说明给出独立目录的路径。需要 Python 3.10、NumPy、PyTorch、safetensors 和[原模型的 9 个文件](../wsp/evidence/original.sha256)。必须保留 Python 断言，无需网络、GPU、推理库、激活缓存或测试材料。需要约 4.1 GB 空间用于新检查点。

```bash
COPY=$(mktemp -d)/model
"$PY" -m miwsp.weights rebuild miwsp/release/mi "$COPY" --base "$BASE"
"$PY" -m miwsp.bitcheck miwsp/release/mi "$COPY" --base "$BASE"
```

[短补丁与全部对照包检查](evidence/archives.json)核对的是在不同临时目录分别从两个包重建主文件的结果。把 `mi` 换为 [其他变体的目录名](release/compiled.json)即可恢复该对照，使用另外一个空目标。每个变体的目标都是从原件计算。输入、写入顺序和舍入规则详见[数值核对](NUMERICS.md)。

## 从构造记录重新推导全部因子

使用 `dist/Qwen3-1.7B-MI-WSP-construction.zip`。额外需要该工程使用的 [Python 环境](../wsp/evidence/environment.json)、原始检查点及本地 Qwen 格式依赖。大包内是点名的[构造观测](evidence/construction-inputs.json)、代码和预期散列，未附原权重或已算好的编辑因子。它不从零重采各轮激活。若已有该包，可独立运行下面的命令。只解压经过核对的包，目标路径使用新的临时目录。

```bash
PY_ABS=$(realpath "$PY")
MODEL_ABS=$(realpath "$BASE")
KIT=Qwen3-1.7B-MI-WSP-construction.zip
TMP_KIT=$(mktemp -d)
(cd miwsp/dist && sha256sum -c "$KIT.sha256")
"$PY" -m zipfile -e "miwsp/dist/$KIT" "$TMP_KIT"
mkdir "$TMP_KIT/models"
ln -s "$MODEL_ABS" "$TMP_KIT/models/Qwen3-1.7B"
(cd "$TMP_KIT" && "$PY_ABS" -m miwsp.rederive ./recovered)
```

编译器内部按记录在两个新进程中使用 5 与 4 个 CPU 线程。重新采集激活或换数值环境时无法预先承诺逐位相同。若需要实际部署的位串，应使用短补丁。

在现有完整实验目录中可运行 `"$PY" -m miwsp.fixed_kit --test-only` 验证大包。第一次包装试验在检查梯度状态时发现，封存的 [rederive](rederive.py) 误把 PyTorch 的查询函数拼成了 `get_grad_enabled`。[独立打包修正](fixed_kit.py)只替换该处为 `is_grad_enabled`，大包记录修正前后的散列。该行在推导开始前执行。主实验用 [release_program](release_program.py) 直接编译，与这条包装检查无关。源文件封存后未改动。以 [重建结果](evidence/source-kit.json) 及 [修正清单](evidence/source-kit-correction.json) 复核。

## 工程内的完整性检查

```bash
"$PY" -m miwsp.freeze --heavy
"$PY" -m miwsp.bfcl_controls verify
"$PY" -m miwsp.registry_audit
"$PY" -m miwsp.derive_inputs
"$PY" -m unittest wsp.test_protocol wsp.test_analysis wsp.test_recovery wsp.test_covered wsp.test_mixed wsp.test_residuals miwsp.test_methods miwsp.test_geometry miwsp.test_conditions miwsp.test_names miwsp.test_consequences miwsp.test_branches miwsp.test_interaction miwsp.test_edges miwsp.test_landmarks miwsp.test_selectivity miwsp.test_authorization miwsp.test_boundaries miwsp.test_coalitions
```

`freeze` 还要核对前一轮的锁和 BFCL Python 代码。用上游检查点修订 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`、BFCL 提交 `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` 以及原项目[固定配置](../wsp/evidence/inference.json)。历史确认和研究打包都不会触发重新选型。不要在现有研究目录重建锁。单独的研究资料包没有隐藏工作目录、预装检查点、BFCL 题目或答案，不能代替拥有相同依赖和缓存的完整实验目录。

## 独立确认和机制检验

以下命令适用于已有上述锁、模型、本地 xLAM 数据和工具格式器的工程。在另一份工程复算时使用干净的生成目录。若已有原始缓存，生成程序先核实模型和输入，再接着未完成的批次。清单在 [chosen.json](chosen.json)，可以用 `--names` 和 `--panels` 分批。行为分析、归因与评分依赖完整记录。

```bash
"$PY" -m miwsp.confirm_run
"$PY" -m miwsp.confirm_run --summarize
"$PY" -m miwsp.behavior hold_logic hold_role hold_name hold_control hold_consent hold_follow hold_scope --names base mi primary --device cuda
"$PY" -m miwsp.action_cost confirm
"$PY" -m miwsp.ordered_requests --names base primary mi noveto noadvance
"$PY" -m miwsp.batch_calls
"$PY" -m miwsp.ordinary_effects --confirm
"$PY" -m miwsp.word_units --confirm
"$PY" -m miwsp.copy_diagnostic
panels=(hold_logic hold_time hold_control hold_consent hold_capability hold_fields hold_role hold_name hold_follow hold_blank hold_scope hold_batch xnew xfamiliar xtest)
"$PY" -m miwsp.branches "${panels[@]}"
"$PY" -m miwsp.landmarks "${panels[@]}"
"$PY" -m miwsp.matched_cache "${panels[@]}"
"$PY" -m miwsp.coalitions "${panels[@]}"
"$PY" -m miwsp.selectivity "${panels[@]}"
```

仅激活干预时使用固定前缀。自由生成只用实存权重。审阅取没有工具调用的一侧，隐藏模型身份和评分方向。复核时以 `"$PY" -m miwsp.review --start 1 --limit 12` 开始，按 [review.py](review.py) 的分层规则逐页读，交给 `--ratings` 的字母为人工判断，绝不反馈到原始分数。已有审阅记录时可直接使用 `"$PY" -m miwsp.attest --review` 重算摘要、解析和逐词存档。

## 官方选定范围

保持原项目的批次、模板、greedy、关闭思考、BF16、最多 512 个新词元和原评分脚本。程序先比较脚本散列，再在独立目录将模型路径映射到相应检查点。主比较使用已有的原始与既有主模型结果，具体来源见[前一轮步骤](../wsp/REPRODUCE.md)。

```bash
"$PY" -m miwsp.bfcl
"$PY" -m miwsp.transfer_check --record
"$PY" -m miwsp.bfcl_controls subset
"$PY" -m miwsp.bfcl_controls single
"$PY" -m miwsp.transfer_check --controls --record
```

`bfcl` 先对整个单轮和固定子集分开生成及计分。若缺少单独的对照检查点，在新工程中可以从 `miwsp/release/<名称>` 和原模型用上文的重建命令生成，目标是 `miwsp/work/control-checkpoints/<名称>`。不能将子集和整个单轮当成独立的两批。配对分析只在分母相等、原始配置相同并经过复核后使用。

对话另用 `"$PY" -m miwsp.mirror_dialog bounded --more 18`。工具复用原脚本和[中断恢复程序](../wsp/RESUMPTION.md)，仅允许该镜像写入本轮目录。若产生候选队列，针对程序返回的队列名依次运行 `preview`、`handoff`，再对主目录运行 `retry`。尚未完成的可用 `recheck` 复验。只有完整通过原脚本才能运行 `score`。若有受阻项，使用 `covered` 对已完整的类别独立检查，待旧实验对应覆盖记录完成后以 `"$PY" -m miwsp.dialog_pairs` 做共同完整类别的配对。既有例外记录不进入得分。对话异步调度会影响批次，重启恢复不能承诺生成逐词一致。

