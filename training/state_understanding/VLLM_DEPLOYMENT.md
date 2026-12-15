# vLLM 0.17.1 部署与对照

继续使用服务器现有的 `qwen35` 环境及 vLLM 0.17.1，不安装或升级任何依赖。
本次不重新训练、不重建数据、不重跑完整验证集，也不接入在线agent。

## 1. 更新代码

将 `state_understanding_vllm_deployment_v1.zip` 上传到 `/data/wsc/data/Agent/`：

```bash
cd /data/wsc/data/Agent/state_understanding
unzip -o ../state_understanding_vllm_deployment_v1.zip
conda activate qwen35
```

保留上次的 `results/inference_deployment_v1/` 目录。它必须包含 `selection.json` 和
`bf16_merged/{summary.json,predictions.jsonl}`，用于复用相同的3条输入和已有基线。

## 2. 导出合并权重（只做一次）

```bash
CUDA_VISIBLE_DEVICES=0 python -u deploy_vllm.py export \
  --selection results/inference_deployment_v1/selection.json \
  --output runs/qwen3_8b_partner_prompt_v4/merged_bf16
```

源模型、adapter和revision直接取自上次保存的配置。
使用与上次 `bf16_merged` 相同的合并函数，导出完整BF16权重和tokenizer。
需要额外约16GB磁盘空间，不修改原模型或adapter。完成后生成 `deployment.json`。
导出进程退出后会释放GPU；不要在同一张卡同时运行其他模型。
已成功导出则跳过这一步，不要重复覆盖。失败留下的不完整目录不能直接用于后续步骤，需改用新的输出目录重导出。

## 3. 运行vLLM小样本对照

```bash
CUDA_VISIBLE_DEVICES=0 python -u deploy_vllm.py benchmark \
  --selection results/inference_deployment_v1/selection.json \
  --model runs/qwen3_8b_partner_prompt_v4/merged_bf16 \
  --output results/inference_vllm_v1
```

脚本自动在本机空闲端口启动vLLM，等待就绪，预热后逐条测量相同的3个样本，最后关闭本次启动的服务和worker。
无需手动管理第二个终端，不会关闭其他服务。首次启动可能需要几分钟编译和捕获CUDA Graph，
此耗时与预热单独记录，不计入回复延迟。每条输入预热8个token；正式生成仍使用原配置的1024预算。
启动期间每30秒提示一次，详细信息写入 `server.log`。若启动失败，先提供该文件，不要盲目重装环境。

对照设置：

- 直接通过 `/v1/completions` 传递上次的Token ID，验证服务实际收到的输入完全相同，不重新套用聊天模板。
- 保留原有空thinking前缀、greedy、seed、生成预算和EOS；不启用JSON约束或更换评分器。
- 单GPU、单并发，开启vLLM默认的优化执行路径；关闭跨请求前缀缓存，防止预热复用同一输入人为缩短TTFT。
- 模型常驻加载，所有加载、编译和预热均在正式计时之前。
- 请求仅访问 `127.0.0.1`，不调用外部API、不使用API额度。

## 4. 查看和回传结果

- `comparison.json`：与上次Transformers BF16合并结果的速度、样本评分和输出数量对照。
- `predictions.jsonl`：逐条输入/输出token数、TTFT、解码速度、完整回答和评分；也记录实际返回的token。
- `run.json`：实际vLLM版本、启动命令、加载时间、显存快照和计时范围。
- `summary.json`：本次3条结果汇总。
- `server.log`：vLLM启动、编译、CUDA Graph、模型执行信息。
- 失败时的 `failure.json`：错误与日志位置。

把整个 `results/inference_vllm_v1/` 目录传回即可。暂时不要因此重跑完整验证集。

本次vLLM耗时包含本机HTTP、进程通信和服务端解码处理；上次HF耗时为GPU生成wall time，
TTFT/解码用CUDA事件。新结果是客户端观测延迟，不是严格相同计时器下的纯GPU对照。
首包可能包含多个token，解码吞吐会扣除首包token数，不把它们重复算作后续解码。
输出文本统一使用HF tokenizer从实际生成token解码后再评分，服务端原始文字也保留。
显存记录为设备快照，不是vLLM内部峰值；vLLM会预留KV cache，不能直接当作模型本体显存。
3条样本只用于部署排查，不能用`facts_correct`推断完整验证集准确率。

## 5. 后续常驻服务（本次对照不必执行）

```bash
CUDA_VISIBLE_DEVICES=0 python -u deploy_vllm.py serve \
  --model runs/qwen3_8b_partner_prompt_v4/merged_bf16 --port 8008
```

提供 `http://127.0.0.1:8008/v1` 的OpenAI兼容接口，终端保持运行，Ctrl+C停止。
这里只提供服务入口，没有自动修改agent的模型或路由配置，也没有开放公网访问。

实现依据：
- [vLLM 0.17.1 completion请求协议](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/entrypoints/openai/completion/protocol.py)
- [vLLM 0.17.1 流式completion实现](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/entrypoints/openai/completion/serving.py)
- [vLLM 0.17.1 引擎参数](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/engine/arg_utils.py)
