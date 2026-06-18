# FakeMamba

[Fake-Mamba](https://arxiv.org/abs/2508.09294v1) 语音深度伪造检测模型的复现与机制可解释性分析。

本项目基于Fake-Mamba官方框架（冻结XLS-R 300M + PN-BiMamba后端），拓展了受控三路对比与机制可解释性研究。

## 实验结果

### 检测性能

| 模型 | LA Eval EER (%) | DF Eval EER (%) |
|------|:-:|:-:|
| **Fake-Mamba** | **0.244** | **3.783** |
| Plain Mamba | 1.262 | 9.189 |
| Transformer | 1.523 | 6.637 |

<p align="center">
  <img src="docs/figures/image4.png" width="55%"/>
  <br><em>图 1 三模型 EER 对比（Dev / LA Eval / DF Eval）</em>
</p>

### 训练曲线

<p align="center">
  <img src="docs/figures/image1.jpeg" width="80%"/>
  <br><em>图 2 Fake-Mamba</em>
</p>
<p align="center">
  <img src="docs/figures/image2.jpeg" width="80%"/>
  <br><em>图 3 Plain Mamba</em>
</p>
<p align="center">
  <img src="docs/figures/image3.jpeg" width="80%"/>
  <br><em>图 4 Transformer</em>
</p>

### 扰动敏感性

20ms sine_blip 局部扰动下的 Logit L2 变化量：

| 模型 | Bonafide | Spoof |
|------|:-:|:-:|
| **Fake-Mamba** | **0.176** | **0.248** |
| Plain Mamba | 0.602 | 0.456 |
| Transformer | 0.350 | 0.231 |

<p align="center">
  <img src="docs/figures/image5.png" width="55%"/>
  <br><em>图 5 三模型扰动敏感性对比</em>
</p>

### 多扰动家族效应量

| 扰动类型 | 条件 | Fake-Mamba | Transformer | Cohen's d |
|----------|------|:-:|:-:|:-:|
| band_noise_high | bonafide | 5.735 | 1.559 | **3.283** |
| band_noise_mid | bonafide | 5.635 | 1.386 | **3.037** |
| dropout | spoof | 0.077 | 0.012 | 1.314 |
| gaussian | bonafide | 0.249 | 0.098 | 0.906 |

<p align="center">
  <img src="docs/figures/image9.png" width="65%"/>
  <br><em>图 6 各扰动家族敏感性对比</em>
</p>

### Selective Scan 隐变量相关性

| 内部变量 | Bonafide r | Spoof r |
|----------|:-:|:-:|
| delta（末层） | **0.980** | **0.932** |
| delta（首层） | 0.960 | 0.930 |
| C | 0.694 | 0.920 |
| B | 0.704 | 0.832 |

<p align="center">
  <img src="docs/figures/image10.png" width="55%"/>
  <br><em>图 7 内部变量与 Logit 变化相关性</em>
</p>

### Delta 因果消融

| 干预方式 | Bonafide ratio | Spoof ratio |
|----------|:-:|:-:|
| zero_delta | 0.9992 | 0.9974 |
| mean_delta | 1.0000 | 1.0000 |
| frozen_clean_delta | 1.0000 | 1.0000 |

结论：单独消融 delta 无法阻断敏感行为，性能优势源自多变量协同效应。

### 样本级分层激活

<p align="center">
  <img src="docs/figures/image11.jpeg" width="55%"/>
  <br><em>图 8 频谱差分与各模型层响应</em>
</p>
<p align="center">
  <img src="docs/figures/image12.jpeg" width="60%"/>
  <br><em>图 9 各模型分层响应强度分布</em>
</p>

## 快速开始

**环境**：Python 3.10, CUDA 11.8

```bash
conda create -n fakemamba python=3.10 && conda activate fakemamba
pip install torch==2.1.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu118
cd dependency && pip install -r requirements.txt
```

另需 `xlsr2_300m.pt` 放置于项目根目录，fairseq 源码放置于 `cite/Fake-Mamba/fairseq-src/`。

```bash
# 训练
python src/runners/train_fakemamba_local.py
python src/runners/train_mamba_plain_local.py
python src/runners/train_transformer_local.py

# 评估
python src/runners/eval_three_models_eer.py
python src/runners/eval_three_models_df_eer.py

# 机制分析
python src/runners/mechanism_final.py
python src/runners/three_model_mechanism.py
python src/runners/probe_delta_bc.py
```

## 致谢

- [Fake-Mamba (Xi Xuan et al., ASRU 2025)](https://arxiv.org/abs/2508.09294v1) | [ASVspoof](https://www.asvspoof.org/) | [XLS-R / fairseq](https://github.com/facebookresearch/fairseq)

## 许可证

[MIT](LICENSE)
