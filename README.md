This repository contains the code accompanying the ICML 2026 paper
"Beyond Buffer Limits: Energy-Based Data Reassembly for Continual Learning"
Paper [link](https://openreview.net/forum?id=cbicSAXMWQ).


#### Requirements to run the code:

---

1. Python 3.12.3
2. PyTorch 2.8.0
3. Torchvision 0.23.0
4. CUDA 12.8
5. NumPy 2.3.2

Additional dependencies can be installed using:

```bash
pip install -r requirements.txt
```

#### Dataset preparation:

---

The following four datasets are used in our experiments:

- Split CIFAR-10
- Split CIFAR-100
- Split TinyImageNet
- Split ImageNet-R

The datasets are expected to be downloaded automatically when running
the corresponding experiments.

#### Experiments:

---

Training scripts and corresponding experimental results for all four
datasets are provided in the
[benchmark_results](benchmark_results/) directory.

### Reference

---

If you find our work useful, please cite:

```bibtex
@inproceedings{wangbeyond,
    title     = {Beyond Buffer Limits: Energy-Based Data Reassembly for Continual Learning},
    author    = {Wang, Zhenyi and Sun, Yixuan and Wang, Yue and Chen, Zhong and Huang, Heng},
    booktitle = {Forty-third International Conference on Machine Learning}
}
```

### Acknowledgment

---

Our implementation is based on
[Mammoth](https://github.com/aimagelab/mammoth)
We thank the authors for making their code publicly available.