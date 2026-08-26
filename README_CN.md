# LiST: Local-Simplex Test-Time LoRA Fusion (Accepted by Findings of Conference on Empirical Methods in Natural Language Processing 2026)

[English](README.md) | 中文

## 目录

```text
LiST/
├── checkpoints/  # 所需的 LoRA checkpoint
└── src/
    ├── deepseek_7b/
    ├── qwen3_8b/
    ├── qwen3_vl_8b/
    └── llava_v1_5_7b/
        ├── model/   # LiST
        ├── config/  # config.yaml
        ├── eval/    # 验证代码
        └── tools/   # 离线构建与通用工具
```

四个模型目录均采用相同结构。Qwen/LLaVA 评测包保留原目录层级。

## 安装

```bash
conda create -n LiST python=3.10
conda activate LiST
pip install -r requirements.txt
```

## 主干模型

<table border="1" cellspacing="0" cellpadding="6" style="border-collapse: collapse;">
  <thead>
    <tr>
      <th align="center" style="border: 1px solid; text-align: center;">主干模型</th>
      <th align="center" style="border: 1px solid; text-align: center;">链接</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" style="border: 1px solid; text-align: center;">DeepSeek-7B</td>
      <td align="center" style="border: 1px solid; text-align: center;"><a href="https://huggingface.co/deepseek-ai/deepseek-llm-7b-base">DeepSeek 7B</a></td>
    </tr>
    <tr>
      <td align="center" style="border: 1px solid; text-align: center;">Qwen3-8B</td>
      <td align="center" style="border: 1px solid; text-align: center;"><a href="https://huggingface.co/Qwen/Qwen3-8B">Qwen3 8B</a></td>
    </tr>
    <tr>
      <td align="center" style="border: 1px solid; text-align: center;">Qwen3-VL-8B</td>
      <td align="center" style="border: 1px solid; text-align: center;"><a href="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct">Qwen3-VL 8B</a></td>
    </tr>
    <tr>
      <td align="center" style="border: 1px solid; text-align: center;">LLaVA-v1.5-7B</td>
      <td align="center" style="border: 1px solid; text-align: center;"><a href="https://huggingface.co/liuhaotian/llava-v1.5-7b">LLaVA-v1.5 7B</a></td>
    </tr>
  </tbody>
</table>

## 配置

```text
src/deepseek_7b/config/config.yaml
src/qwen3_8b/config/config.yaml
src/qwen3_vl_8b/config/config.yaml
src/llava_v1_5_7b/config/config.yaml
```

## LoRA Checkpoint

按照各模型配置中的 `paths.checkpoints_root`，将各任务所需的 LoRA checkpoint 放在 `checkpoints/` 下：

```text
checkpoints/
├── deepseek_7b/output_<task>/
├── qwen3_8b/output_<task>_qwen3_8b/
├── qwen3_vl_8b/output_<task>/
└── llava_v1_5_7b/output_<task>/
```

每个任务目录需要包含 `adapter_config.json` 和 `adapter_model.safetensors`（或 `adapter_model.bin`），可以直接放置，也可以位于 `checkpoint-*` 子目录中。

## 离线工件

```bash
python src/qwen3_8b/tools/generate_task_vectors.py
python src/qwen3_8b/tools/build_offline_artifacts.py
```

其他模型替换命令中的模型目录。

## 有标签验证集

```bash
python src/deepseek_7b/eval/scripts/run_tta_eval.py --split validation --task sst2
python src/qwen3_8b/eval/scripts/run_tta_eval.py --split validation --task mrpc
python src/qwen3_vl_8b/eval/scripts/run_tta_eval.py --split validation --task scienceqa
python src/llava_v1_5_7b/eval/scripts/run_tta_eval.py --split validation --task vqav2
```

全部任务使用 `--all-tasks`。

## 引用

- [RobustMerge 固定版本](https://github.com/AuroraZengfh/RobustMerge/tree/12128022190516cc93a549cc4931112ce4bdcda3)
- [LLaVA 官方仓库](https://github.com/haotian-liu/LLaVA)
- [LLaVA-v1.5](https://arxiv.org/abs/2310.03744)
- [RobustMerge](https://arxiv.org/abs/2502.17159)

```bibtex
@inproceedings{liu2024improved,
  title={Improved Baselines with Visual Instruction Tuning},
  author={Liu, Haotian and Li, Chunyuan and Li, Yuheng and Lee, Yong Jae},
  booktitle={CVPR},
  year={2024}
}

@inproceedings{zeng2025robustmerge,
  title={RobustMerge: Parameter-Efficient Model Merging for MLLMs with Direction Robustness},
  author={Zeng, Fanhu and Guo, Haiyang and Zhu, Fei and Shen, Li and Tang, Hao},
  booktitle={NeurIPS},
  year={2025}
}
```
