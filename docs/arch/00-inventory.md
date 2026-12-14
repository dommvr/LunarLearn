# LunarLearn — Architecture Inventory

> Od zadania F0.0 pakiet nazywa się `lunarlearn`; ścieżki `LunarLearn/…` w tym dokumencie czytaj jako `lunarlearn/…`.

Generated 2026-08-05 from working tree at `main` @ `681c9c4`, by parsing every
`.py` file with Python's `ast` module (imports, `__init__` re-exports, class/function
definitions) and by attempting a real `import` of each subpackage. Nothing here is
inferred from names alone.

Scope: 389 Python files, 44,913 lines, all under `LunarLearn/`. (Line counts throughout
are physical lines including a final line without a trailing newline; `wc -l` reports
44,579 for the same tree.)

---

## 0. Note on `docs/status-notes.md`

The instruction was to exclude anything listed as dead in `docs/status-notes.md`.
That file currently contains only the unfilled template:

```
Dead / ignore: <paths — stubs, abandoned experiments, scratch files>
Half-finished: <paths — implemented but known incomplete>
Known broken: <short list, no explanation of why>
```

The angle-bracket placeholders were never replaced, so **no paths are actually
listed as dead and nothing has been excluded**. Everything in the tree is inventoried
below. Where a module looks abandoned or non-functional on the evidence of its own
contents, that is called out in §5 rather than silently dropped — those are
observations, not exclusions, and the file's author is the one who should decide.

`TODO.txt` at repo root is a live task list and corroborates several of the
observations in §5 (e.g. "finish quantization", "add save/load", "gradientchecker").

---

## 1. Import health (read this before §2 and §3)

**The package does not currently import.** Every subpackage except `LunarLearn`
itself (empty `__init__.py`) and `LunarLearn.tokenizer` (self-contained) raises on
import. Verified by running `python -c "import <pkg>"` for each:

| Package | Result |
|---|---|
| `LunarLearn` | OK (empty `__init__.py`) |
| `LunarLearn.tokenizer` | OK |
| `LunarLearn.nn` (+ every `nn.*`) | `ModuleNotFoundError: No module named 'ops'` |
| `LunarLearn.core`, `.core.tensor`, `.amp`, `.ml`, `.data`, `.train`, `.utils`, `.quantization`, `.core.engine` | `ImportError: cannot import name 'Module' from partially initialized module 'LunarLearn.nn' (most likely due to a circular import)` |

Two independent root causes, both in the same file:

**(a) Implicit-relative imports** — [core/tensor/tensor.py:3](LunarLearn/core/tensor/tensor.py:3)
and [:23](LunarLearn/core/tensor/tensor.py:23) use `from ops import (...)` and
`from utils import ensure_tensor`. Python 3 has no implicit relative imports, so
these look for top-level `ops`/`utils`. The sibling modules
`LunarLearn/core/tensor/ops.py` and `.../utils.py` do exist.

**(b) A hard import cycle through the package `__init__` files.** Exact chain from
the traceback of `import LunarLearn.core`:

```
LunarLearn/core/__init__.py:1        from .tensor.tensor import Tensor
  LunarLearn/core/tensor/__init__.py:1  from .tensor import Tensor
    LunarLearn/core/tensor/tensor.py:2  from LunarLearn.nn import Stateful
      LunarLearn/nn/__init__.py:2       from .module import Module
        LunarLearn/nn/module.py:3       from LunarLearn.nn.layers import BaseLayer
          LunarLearn/nn/layers/__init__.py:1  from .base_layer import BaseLayer
            LunarLearn/nn/layers/base_layer.py:2  from LunarLearn.nn import Module   ← ImportError
```

`nn/stateful.py` (13 lines, zero imports) looks like it was written specifically to
break this cycle, but `core.tensor.tensor` reaches it via `LunarLearn.nn` (the
package) rather than `LunarLearn.nn.stateful` (the module), so the whole `nn`
`__init__` executes first and the cycle re-forms.

Consequence for the rest of this document: §2 and §3 are derived statically from
source, so they describe the API and graph as *written*. None of it is reachable at
runtime today.

---

## 2. Directory tree

Purposes below were read off the files in each directory, not off the directory name.

```
LunarLearn/                       Package root. __init__.py is EMPTY — no top-level API;
│                                 every entry point is a subpackage import.
├── core/                         Re-export hub only: __init__.py pulls Tensor/Parameter/ops
│   │                             out of tensor/ and 18 device/dtype setters out of backend/.
│   ├── backend/                  Array-namespace switch: binds `xp` to numpy or cupy, owns
│   │                             global dtype / mixed-precision / seed / memory state, loads
│   │                             lunar_config.yaml + CLI overrides, and defines context
│   │                             managers for temporary device/precision/no-grad scopes.
│   ├── engine/                   Pre-refactor procedural engine (forward/backward propagation,
│   │                             im2col, grad clipping, config (de)serialization) written
│   │                             against a flat module layout that no longer exists. See §5.
│   └── tensor/                   The autograd system: Tensor, Parameter, the ~4.1k-line op
│                                 library with backward rules, and shape/graph/checkpoint
│                                 helpers (im2col, upsample, topo-sort, RecurrentDropout).
├── amp/                          Mixed-precision: per-op dtype dispatch table and static /
│                                 dynamic loss scalers with inf/nan detection.
├── nn/                           Neural-net building blocks. Root files hold Stateful (bare
│   │                             state_dict/get_config protocol), Module (model base), and
│   │                             the ModuleList / SharedBlock / Sequential containers.
│   ├── activations/              Tensor-in/Tensor-out activation functions plus the
│   │                             ACTIVATIONS name→fn registry and get_activation lookup.
│   ├── initializations/          Weight init schemes (He/Xavier/LeCun/Orthogonal) and the
│   │                             initialize_weights driver used by every parametric layer.
│   ├── layers/                   46 files, one layer class each: conv (N-d + transpose),
│   │                             pooling, normalization, dropout, embedding, recurrent
│   │                             cells and wrappers, patch/positional embedding, plus the
│   │                             BaseLayer build/forward/param-collection protocol.
│   ├── loss/                     Loss classes over Tensor (BCE/CE/Focal/Huber/KL/Dice/
│   │                             Triplet/YOLO) sharing a BaseLoss reduction interface.
│   ├── normalization/            Weight *reparameterizations* applied to a Parameter
│   │                             (spectral norm, weight norm) — not activation norm layers.
│   ├── regularizers/             Penalty objects attached to layers: norm penalties, plus
│   │                             curvature/geometry ones (Jacobian, Hessian trace, Fisher,
│   │                             SAM, contractive, information bottleneck) and raw hooks.
│   ├── resblocks/                Residual block family (basic, bottleneck, pre-activation,
│   │                             ResNeXt, SE, wide) over a shared BaseResBlock shortcut rule.
│   ├── inception/                Multi-branch concat blocks: a generic Inception container
│   │                             plus V1/V2/ResNet/ResNeXt branch configurations.
│   ├── deepsupervision/          Auxiliary-head loss plumbing: attaches extra classifiers at
│   │                             intermediate depths and weights their losses on a schedule.
│   ├── gans/                     Adversarial training: Generator/Discriminator reference
│   │                             nets, a GAN driver with EMA, the four standard adversarial
│   │                             objectives, and R1/gradient penalties.
│   ├── transformer/              Encoder/decoder blocks, MultiHeadAttention (with GQA and
│   │   │                         optional LoRA), full Transformer, ViT and Swin assemblies.
│   │   ├── attention/            Interchangeable attention kernels (scaled dot-product,
│   │   │                         causal, local, windowed, linear, flash-like) — all layers.
│   │   └── utils/                Mask construction and rotary/sinusoidal position helpers.
│   │                             NOTE: no __init__.py (implicit namespace package).
│   └── optim/
│       ├── optimizers/           24 optimizers over a BaseOptimizer that owns per-parameter
│       │                         state, grad centralization, clipping and weight decay.
│       ├── schedulers/           23 schedulers that mutate a named attribute on a target
│       │                         object (lr, momentum, loss weight …) per epoch or per step.
│       └── lr_finder/            LR range test: sweeps lr geometrically, tracks smoothed
│                                 loss and grad norm, stops on divergence.
├── train/                        Training loop. trainer.py is the Trainer; the subpackages
│   │                             are the things it composes.
│   ├── callbacks/                Epoch-boundary hooks: early stopping, checkpointing, and a
│   │                             finite-difference gradient checker.
│   ├── metrics/                  28 files: streaming metric classes over a BaseMetric
│   │                             update/compute protocol (classification, ranking, seg, det,
│   │                             NLG, image quality) plus their shared numeric kernels.
│   ├── finetuning/               Parameter-efficient adaptation: LoRA, adapters, prompt
│   │                             tuning, BitFit, head replacement — all mutate a built model.
│   ├── freezemanager/            Selective requires_grad control by name/pattern/depth.
│   ├── gradient_processor/       Option-driven grad post-processing pipeline (clip by
│   │                             norm/value/layer, centralize, unscale) applied before step.
│   ├── scheduler_manager/        Fans one step()/epoch tick out to schedulers registered
│   │                             against model, optimizer and deep-supervision targets.
│   ├── utils/                    One helper: threshold-based accuracy on Tensors.
│   ├── scripts/                  Runnable training entry points (currently only DINO).
│   └── models/                   Reference architectures assembled from nn/ primitives.
│       ├── vision/               Classification backbones: AlexNet, VGG, ResNet/ResNeXt,
│       │                         GoogLeNet, MobileNetV2, EfficientNet, RegNet, ConvNeXt,
│       │                         ViT, DeiT, Swin, DINO — each with named size variants.
│       ├── nlp/                  GPT-2, BERT, LLaMA, T5 built on nn.transformer, each with
│       │                         the published size presets.
│       ├── segmentation/         U-Net and DeepLabV3/V3+ (ASPP) dense-prediction heads.
│       ├── detection/            YOLOv3 and Faster R-CNN, plus the box/anchor/NMS/target-
│       │                         assignment math they and YOLOLoss share.
│       ├── diffusion/            DDPM: noise schedule, q-sample, training objective, sampler.
│       └── hybrid/               Multi-modal / multi-domain combinations: CLIP (dual encoder
│                                 + contrastive loss) and a ConvLSTM video classifier.
├── data/                         Data layer; __init__ just re-exports the four subpackages.
│   ├── dataloader/               Dataset base classes and ~20 concrete/wrapper datasets,
│   │                             the batching DataLoader, task-specific collate functions,
│   │                             and index-level splitters (KFold, stratified, shuffle).
│   ├── datasets/                 Downloaders/parsers for 25 real public datasets (iris …
│   │                             CIFAR, IMDB, MovieLens, VOC2007), with cache + checksum
│   │                             handling in utils.py.
│   ├── synthetic/                34 generators, one per file: tabular, image, sequence,
│   │                             detection/segmentation, video, QA and recsys tasks, over a
│   │                             shared rasterization/noise/sampling toolkit in utils.py.
│   └── augmentation/             Transform objects by modality (image, tabular, text, time
│                                 series) plus Compose/RandomApply/RandomChoice combinators
│                                 and batch-level mixing (mixup, cutmix, SMOTE, ADASYN).
├── ml/                           Classical ML with an sklearn-shaped API (fit/predict/
│   │                             transform/score) on the same xp backend as nn/. base.py
│   │                             holds Estimator + the Regressor/Classifier/Cluster/
│   │                             Transform mixins that supply score().
│   ├── linear/                   OLS, ridge, lasso, elastic net (coordinate descent),
│   │                             logistic regression (gradient descent via nn optimizers).
│   ├── tree/                     CART classifier/regressor and the shared _TreeNode.
│   ├── ensemble/                 Random forests, AdaBoost, gradient boosting (both tasks),
│   │                             over ml/tree as the weak learner.
│   ├── svm/                      Linear SVC/SVR trained by subgradient descent on hinge /
│   │                             epsilon-insensitive loss.
│   ├── naive_bayes/              Gaussian, multinomial and Bernoulli NB with smoothing.
│   ├── neighbors/                Brute-force kNN: shared neighbor search + classifier/regressor.
│   ├── cluster/                  KMeans, MiniBatchKMeans, and EM-fitted GaussianMixture.
│   ├── decomp/                   Dimensionality reduction: PCA, IncrementalPCA, LDA.
│   ├── recommender/              Matrix factorization for explicit ratings, with and without
│   │                             user/item bias terms; SGD over observed entries.
│   └── preprocessing/            Fit/transform feature prep: scalers, normalizers, imputer,
│                                 polynomial expansion, label and one-hot encoders.
├── tokenizer/                    Subword tokenizers (BPE, Unigram) trained from scratch, and
│                                 a flag→regex pre-tokenizer pattern builder. The only
│                                 subpackage with no dependency on core/.
├── quantization/                 4-bit block-wise quantize/dequantize kernels plus a
│                                 quantized-model wrapper and a QAT autocast scaffold.
├── utils/
│   ├── bar/                      Terminal progress bar for the training loop.
│   └── loggers/                  History (per-epoch metric store, save/load/plot) and
│                                 GradsLogger (per-layer gradient statistics).
└── (root files)                  lunar_config.yaml — defaults read by core/backend/config.py.
                                  tekst.txt, .DS_Store — not referenced by any module.
```

---

## 3. Public API surface

Every name reachable through a package `__init__.py`, with its signature and the
`file:line` where it is actually defined (not where it is re-exported). Derived by
walking each `__init__.py`'s `__all__` and following re-export chains to the defining
`ClassDef`/`FunctionDef`/`Assign`.

Class signatures show the `__init__` parameters with `self` stripped; a bare
`class X` means no `__init__` is defined on that class.

There is **no top-level API**: `LunarLearn/__init__.py` is empty (0 bytes), so
`import LunarLearn` exposes nothing and every name below must be imported from its
subpackage.

Three `__all__` entries do not resolve and would raise on import even after the §1
issues are fixed:

| Export | Package | Problem |
|---|---|---|
| `InceptionBranch` | `nn.inception` | [`__init__.py:2`](LunarLearn/nn/inception/__init__.py:2) imports `.inception_branch`; no such file exists anywhere in the tree and no class of that name is defined. |
| `CyclicLR` | `nn.optim.schedulers` | [`__init__.py:6`](LunarLearn/nn/optim/schedulers/__init__.py:6) reads `from cyclic_lr import CyclicLR` — missing the leading dot. `nn/optim/schedulers/cyclic_lr.py` exists and defines the class. |
| `GradientChecker` | `train.callbacks` | Listed in `__all__` at [`__init__.py:7`](LunarLearn/train/callbacks/__init__.py:7) but never imported. `gradient_check.py` defines a *function* `gradient_check` (imported at line 2 but absent from `__all__`). `TODO.txt` line 19 still lists "gradientchecker". |

#### `LunarLearn.core`
<sub>LunarLearn/core/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `Tensor` | class | `class Tensor(data, requires_grad=False, dtype=None) *(bases: Stateful)*` | LunarLearn/core/tensor/tensor.py:28 |
| `Parameter` | class | `class Parameter(data, requires_grad=True) *(bases: Stateful)*` | LunarLearn/core/tensor/parameter.py:7 |
| `ops` | submodule | re-exported subpackage/module `LunarLearn.core.tensor.ops` | LunarLearn/core/__init__.py:3 |
| `gpu_available` | function | `def gpu_available() -> bool` | LunarLearn/core/backend/backend.py:61 |
| `is_gpu` | function | `def is_gpu() -> bool` | LunarLearn/core/backend/backend.py:66 |
| `device_name` | function | `def device_name() -> str` | LunarLearn/core/backend/backend.py:71 |
| `get_device` | function | `def get_device() -> str` | LunarLearn/core/backend/backend.py:84 |
| `memory_info` | function | `def memory_info()` | LunarLearn/core/backend/backend.py:89 |
| `synchronize` | function | `def synchronize()` | LunarLearn/core/backend/backend.py:105 |
| `warmup_cupy` | function | `def warmup_cupy(iterations: int=3, size: int=512)` | LunarLearn/core/backend/backend.py:158 |
| `use_gpu` | function | `def use_gpu(warmup: bool=True)` | LunarLearn/core/backend/backend.py:174 |
| `use_cpu` | function | `def use_cpu()` | LunarLearn/core/backend/backend.py:192 |
| `set_seed` | function | `def set_seed(seed: int)` | LunarLearn/core/backend/backend.py:211 |
| `set_float` | function | `def set_float(float_: str='float32')` | LunarLearn/core/backend/backend.py:223 |
| `set_dtype` | function | `def set_dtype(dtype: str='float32')` | LunarLearn/core/backend/backend.py:231 |
| `set_compute_float` | function | `def set_compute_float(dtype: str='float16')` | LunarLearn/core/backend/backend.py:246 |
| `set_mixed_precision` | function | `def set_mixed_precision(enabled: bool=True)` | LunarLearn/core/backend/backend.py:260 |
| `set_scaling_factor` | function | `def set_scaling_factor(scale: float=1024)` | LunarLearn/core/backend/backend.py:266 |
| `set_safety_factor` | function | `def set_safety_factor(factor: float=0.8)` | LunarLearn/core/backend/backend.py:272 |
| `is_grad_enabled` | function | `def is_grad_enabled() -> bool` | LunarLearn/core/backend/backend.py:281 |

#### `LunarLearn.core.tensor`
<sub>LunarLearn/core/tensor/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `Tensor` | class | `class Tensor(data, requires_grad=False, dtype=None) *(bases: Stateful)*` | LunarLearn/core/tensor/tensor.py:28 |
| `Parameter` | class | `class Parameter(data, requires_grad=True) *(bases: Stateful)*` | LunarLearn/core/tensor/parameter.py:7 |
| `RecurrentDropout` | class | `class RecurrentDropout(mask_shape: tuple[int, ...], keep_prob: float, training: bool=True)` | LunarLearn/core/tensor/utils.py:1485 |
| `ensure_tensor` | function | `def ensure_tensor(obj, dtype=None)` | LunarLearn/core/tensor/utils.py:13 |
| `normalize_index` | function | `def normalize_index(idx)` | LunarLearn/core/tensor/utils.py:25 |
| `promote_dtype` | function | `def promote_dtype(*dtypes)` | LunarLearn/core/tensor/utils.py:37 |
| `unbroadcast` | function | `def unbroadcast(grad, shape)` | LunarLearn/core/tensor/utils.py:63 |
| `trace_graph` | function | `def trace_graph(tensor, depth=0, visited=None)` | LunarLearn/core/tensor/utils.py:78 |
| `debug_topo` | function | `def debug_topo(tensor: Tensor)` | LunarLearn/core/tensor/utils.py:88 |
| `checkpoint` | function | `def checkpoint(fn, *args, **kwargs)` | LunarLearn/core/tensor/utils.py:114 |
| `im2col` | function | `def im2col(X, kernel_size, s, dilation=1, groups=1)` | LunarLearn/core/tensor/utils.py:1266 |
| `col2im` | function | `def col2im(cols, X_shape, kernel_size, s, dilation=1, groups=1)` | LunarLearn/core/tensor/utils.py:1299 |
| `im2col_transpose` | function | `def im2col_transpose(X, kernel_size, s, output_shape, padding=0, dilation=1, groups=1)` | LunarLearn/core/tensor/utils.py:1331 |
| `col2im_transpose` | function | `def col2im_transpose(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1, groups=1)` | LunarLearn/core/tensor/utils.py:1363 |
| `upsample` | function | `def upsample(x, scale_factor, mode, align_corners)` | LunarLearn/core/tensor/utils.py:1460 |

#### `LunarLearn.amp`
<sub>LunarLearn/amp/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BaseLossScaler` | class | `class BaseLossScaler()` | LunarLearn/amp/loss_scaler.py:6 |
| `StaticLossScaler` | class | `class StaticLossScaler(scale=1024) *(bases: BaseLossScaler)*` | LunarLearn/amp/loss_scaler.py:99 |
| `DynamicLossScaler` | class | `class DynamicLossScaler(init_scale=1024, scale_factor=2, min_scale=1, max_scale=2 ** 16, step=5) *(bases: BaseLossScaler)*` | LunarLearn/amp/loss_scaler.py:112 |
| `dispatch_amp` | function | `def dispatch_amp(opname: str, fn: Callable, *args, **kwargs)` | LunarLearn/amp/amp.py:117 |

#### `LunarLearn.nn`
<sub>LunarLearn/nn/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `Stateful` | class | `class Stateful` | LunarLearn/nn/stateful.py:1 |
| `Module` | class | `class Module() *(bases: Stateful)*` | LunarLearn/nn/module.py:9 |
| `ModuleList` | class | `class ModuleList(modules=None) *(bases: BaseLayer)*` | LunarLearn/nn/container.py:5 |
| `SharedBlock` | class | `class SharedBlock(block) *(bases: BaseLayer)*` | LunarLearn/nn/container.py:69 |
| `Sequential` | class | `class Sequential(*layers) *(bases: Module)*` | LunarLearn/nn/container.py:81 |
| `activations` | submodule | re-exported subpackage/module `LunarLearn.nn.activations` | LunarLearn/nn/__init__.py:7 |
| `deepsupervision` | submodule | re-exported subpackage/module `LunarLearn.nn.deepsupervision` | LunarLearn/nn/__init__.py:8 |
| `inception` | submodule | re-exported subpackage/module `LunarLearn.nn.inception` | LunarLearn/nn/__init__.py:9 |
| `initializations` | submodule | re-exported subpackage/module `LunarLearn.nn.initializations` | LunarLearn/nn/__init__.py:10 |
| `layers` | submodule | re-exported subpackage/module `LunarLearn.nn.layers` | LunarLearn/nn/__init__.py:11 |
| `loss` | submodule | re-exported subpackage/module `LunarLearn.nn.loss` | LunarLearn/nn/__init__.py:12 |
| `normalization` | submodule | re-exported subpackage/module `LunarLearn.nn.normalization` | LunarLearn/nn/__init__.py:13 |
| `optim` | submodule | re-exported subpackage/module `LunarLearn.nn.optim` | LunarLearn/nn/__init__.py:14 |
| `regularizers` | submodule | re-exported subpackage/module `LunarLearn.nn.regularizers` | LunarLearn/nn/__init__.py:15 |
| `resblocks` | submodule | re-exported subpackage/module `LunarLearn.nn.resblocks` | LunarLearn/nn/__init__.py:16 |
| `transformer` | submodule | re-exported subpackage/module `LunarLearn.nn.transformer` | LunarLearn/nn/__init__.py:17 |

#### `LunarLearn.nn.activations`
<sub>LunarLearn/nn/activations/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `ACTIVATIONS` | constant | `ACTIVATIONS = {'None': linear, 'linear': linear, 'sigmoid': sigmoid, 'relu': relu...` | LunarLearn/nn/activations/activations.py:298 |
| `get_activation` | function | `def get_activation(name_or_fn)` | LunarLearn/nn/activations/activations.py:316 |
| `linear` | function | `def linear(x: Tensor, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:12 |
| `sigmoid` | function | `def sigmoid(x: Tensor, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:33 |
| `relu` | function | `def relu(x: Tensor, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:53 |
| `leaky_relu` | function | `def leaky_relu(x: Tensor, alpha=0.01, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:73 |
| `tanh` | function | `def tanh(x: Tensor, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:100 |
| `softmax` | function | `def softmax(x: Tensor, axis=-1, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:122 |
| `log_softmax` | function | `def log_softmax(x: Tensor, axis=-1, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:144 |
| `swish` | function | `def swish(x: Tensor, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:168 |
| `mish` | function | `def mish(x: Tensor, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:189 |
| `gelu` | function | `def gelu(x: Tensor, approximate: bool=True, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:210 |
| `softplus` | function | `def softplus(x: Tensor, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:235 |
| `elu` | function | `def elu(x: Tensor, alpha=1.0, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:255 |
| `selu` | function | `def selu(x: Tensor, **kwargs) -> Tensor` | LunarLearn/nn/activations/activations.py:276 |

#### `LunarLearn.nn.initializations`
<sub>LunarLearn/nn/initializations/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `He` | function | `def He(shape, uniform=False)` | LunarLearn/nn/initializations/initializations.py:23 |
| `Xavier` | function | `def Xavier(shape, uniform=True)` | LunarLearn/nn/initializations/initializations.py:31 |
| `Orthogonal` | function | `def Orthogonal(shape, gain=1.0)` | LunarLearn/nn/initializations/initializations.py:47 |
| `LeCun` | function | `def LeCun(shape, uniform=False)` | LunarLearn/nn/initializations/initializations.py:39 |
| `get_initialization` | function | `def get_initialization(name_or_fn, activation: str=None)` | LunarLearn/nn/initializations/initializations.py:103 |
| `initialize_weights` | function | `def initialize_weights(w_shape, b_shape, w_init, activation, uniform=False, gain=1.0, zero_bias=False, bias_value=None, bias=True)` | LunarLearn/nn/initializations/initializations.py:141 |

#### `LunarLearn.nn.layers`
<sub>LunarLearn/nn/layers/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BaseLayer` | class | `class BaseLayer(trainable: bool=False) *(bases: Stateful)*` | LunarLearn/nn/layers/base_layer.py:9 |
| `Activation` | class | `class Activation(activation: str='linear') *(bases: BaseLayer)*` | LunarLearn/nn/layers/activation.py:11 |
| `AveragePool2D` | class | `class AveragePool2D(pool_size, strides, padding=0) *(bases: BaseLayer)*` | LunarLearn/nn/layers/averagepool2d.py:10 |
| `BatchNorm` | class | `class BatchNorm(ndim, momentum=0.9, epsilon=0.001, zero_init=False) *(bases: BaseLayer)*` | LunarLearn/nn/layers/batchnorm.py:10 |
| `BatchNorm1D` | class | `class BatchNorm1D(momentum=0.9, epsilon=0.001) *(bases: BatchNorm)*` | LunarLearn/nn/layers/batchnorm1d.py:3 |
| `BatchNorm2D` | class | `class BatchNorm2D(momentum=0.9, epsilon=0.001) *(bases: BatchNorm)*` | LunarLearn/nn/layers/batchnorm2d.py:3 |
| `BatchNorm3D` | class | `class BatchNorm3D(momentum=0.9, epsilon=0.001) *(bases: BatchNorm)*` | LunarLearn/nn/layers/batchnorm3d.py:3 |
| `CheckpointBlock` | class | `class CheckpointBlock(block) *(bases: BaseLayer)*` | LunarLearn/nn/layers/checkpoint_block.py:6 |
| `ClassEncoding` | class | `class ClassEncoding(distillation=False) *(bases: BaseLayer)*` | LunarLearn/nn/layers/class_encoding.py:7 |
| `ConvPatchEmbedding` | class | `class ConvPatchEmbedding(patch_size: int=4, emb_dim: int=96, norm: bool=True) *(bases: BaseLayer)*` | LunarLearn/nn/layers/conv_patch_embedding.py:5 |
| `Conv1DTranspose` | class | `class Conv1DTranspose(filters, kernel_size, strides=1, padding=0, activation='linear', w_init='auto', uniform=False, gain=1, groups=1, bias=True) *(bases: ConvTransposeND)*` | LunarLearn/nn/layers/conv_transpose_nd.py:186 |
| `Conv2DTranspose` | class | `class Conv2DTranspose(filters, kernel_size, strides=1, padding=0, activation='linear', w_init='auto', uniform=False, gain=1, groups=1, bias=True) *(bases: ConvTransposeND)*` | LunarLearn/nn/layers/conv_transpose_nd.py:193 |
| `Conv3DTranspose` | class | `class Conv3DTranspose(filters, kernel_size, strides=1, padding=0, activation='linear', w_init='auto', uniform=False, gain=1, groups=1, bias=True) *(bases: ConvTransposeND)*` | LunarLearn/nn/layers/conv_transpose_nd.py:200 |
| `Conv1D` | class | `class Conv1D(filters, kernel_size, strides=1, padding=0, activation='linear', w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True) *(bases: ConvND)*` | LunarLearn/nn/layers/conv_nd.py:200 |
| `Conv2D` | class | `class Conv2D(filters, kernel_size, strides=1, padding=0, activation='linear', w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True) *(bases: ConvND)*` | LunarLearn/nn/layers/conv_nd.py:207 |
| `Conv3D` | class | `class Conv3D(filters, kernel_size, strides=1, padding=0, activation='linear', w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True) *(bases: ConvND)*` | LunarLearn/nn/layers/conv_nd.py:214 |
| `Dense` | class | `class Dense(nodes, activation='linear', w_init='auto', uniform=False, gain=1, keep_prob=1, transpose_weight=False, bias=True, weight_norm=False) *(bases: BaseLayer)*` | LunarLearn/nn/layers/dense.py:10 |
| `DepthwiseSeparableConv2DTranspose` | class | `class DepthwiseSeparableConv2DTranspose(filters, kernel_size, strides=1, padding=0, activation='linear', w_init='auto', uniform=False, gain=1, norm_layer=None, bias=True) *(bases: BaseLayer)*` | LunarLearn/nn/layers/depthwise_separable_conv2d_transpose.py:9 |
| `Dropout` | class | `class Dropout(keep_prob=0.8) *(bases: BaseLayer)*` | LunarLearn/nn/layers/dropout.py:10 |
| `DropPath` | class | `class DropPath(keep_prob: float=0.9) *(bases: BaseLayer)*` | LunarLearn/nn/layers/droppath.py:7 |
| `Embedding` | class | `class Embedding(vocab_size, emb_dim, padding_idx, keep_prob=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/layers/embedding.py:7 |
| `Flatten` | class | `class Flatten() *(bases: BaseLayer)*` | LunarLearn/nn/layers/flatten.py:4 |
| `Concat` | class | `class Concat(axis=0) *(bases: BaseLayer)*` | LunarLearn/nn/layers/concat.py:4 |
| `GlobalAveragePool2D` | class | `class GlobalAveragePool2D() *(bases: BaseLayer)*` | LunarLearn/nn/layers/global_averagepool2d.py:10 |
| `GroupNorm` | class | `class GroupNorm(num_groups, epsilon=1e-05) *(bases: BaseLayer)*` | LunarLearn/nn/layers/groupnorm.py:8 |
| `GRU` | class | `class GRU(hidden_size, return_sequences=False, activation='tanh', w_init='auto', uniform=False, gain=1, stateful=False, recurrent_keep_prob=1.0, zero_bias=True, bias=True) *(bases: RecurrentBase)*` | LunarLearn/nn/layers/gru.py:4 |
| `GRUCell` | class | `class GRUCell(hidden_size, activation='tanh', w_init='auto', uniform=False, gain=1, zero_bias=True, bias=True) *(bases: BaseLayer)*` | LunarLearn/nn/layers/grucell.py:11 |
| `Identity` | class | `class Identity() *(bases: BaseLayer)*` | LunarLearn/nn/layers/identity.py:5 |
| `InstanceNorm` | class | `class InstanceNorm(ndim, epsilon=1e-05) *(bases: BaseLayer)*` | LunarLearn/nn/layers/instancenorm.py:8 |
| `LambdaLayer` | class | `class LambdaLayer(fn) *(bases: BaseLayer)*` | LunarLearn/nn/layers/lambda_layer.py:9 |
| `LayerNorm` | class | `class LayerNorm(epsilon=1e-05, axis=None) *(bases: BaseLayer)*` | LunarLearn/nn/layers/layernorm.py:8 |
| `LeakyReLU` | class | `class LeakyReLU(alpha=0.01) *(bases: BaseLayer)*` | LunarLearn/nn/layers/leaky_relu.py:11 |
| `LSTM` | class | `class LSTM(hidden_size, return_sequences=False, activation='tanh', w_init='auto', uniform=False, gain=1, stateful=False, recurrent_keep_prob=1.0, zero_bias=True, forget_bias=1.0, bias=True) *(bases: RecurrentBase)*` | LunarLearn/nn/layers/lstm.py:4 |
| `LSTMCell` | class | `class LSTMCell(hidden_size, activation='tanh', w_init='auto', uniform=False, gain=1, zero_bias=True, forget_bias=1.0, bias=True) *(bases: BaseLayer)*` | LunarLearn/nn/layers/lstmcell.py:11 |
| `MaxPool2D` | class | `class MaxPool2D(pool_size: int, strides: int, padding=0) *(bases: BaseLayer)*` | LunarLearn/nn/layers/maxpool2d.py:10 |
| `PatchEmbedding` | class | `class PatchEmbedding(patch_size: int=16, emb_dim: int=768, norm: bool=True) *(bases: BaseLayer)*` | LunarLearn/nn/layers/patch_embedding.py:4 |
| `PatchMerging` | class | `class PatchMerging(input_resolution, dim, norm: bool=True) *(bases: BaseLayer)*` | LunarLearn/nn/layers/patch_merging.py:5 |
| `PositionalEncoding` | class | `class PositionalEncoding(emb_dim, max_len, mode='sinusoidal') *(bases: BaseLayer)*` | LunarLearn/nn/layers/positional_encoding.py:7 |
| `RecurrentBase` | class | `class RecurrentBase(cell_class, hidden_size, return_sequences=False, activation='tanh', w_init='auto', uniform=False, gain=1, stateful=False, recurrent_keep_prob=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/layers/recurrent_base.py:11 |
| `ReLU` | class | `class ReLU() *(bases: BaseLayer)*` | LunarLearn/nn/layers/relu.py:10 |
| `Reshape` | class | `class Reshape(*shape) *(bases: BaseLayer)*` | LunarLearn/nn/layers/reshape.py:4 |
| `RMSNorm` | class | `class RMSNorm(normalize_shape, epsilon=1e-05) *(bases: BaseLayer)*` | LunarLearn/nn/layers/rmsnorm.py:8 |
| `RNN` | class | `class RNN(hidden_size, return_sequences=False, activation='tanh', w_init='auto', uniform=False, gain=1, stateful=False, recurrent_keep_prob=1.0, zero_bias=True, bias=True) *(bases: RecurrentBase)*` | LunarLearn/nn/layers/rnn.py:9 |
| `RNNCell` | class | `class RNNCell(hidden_size, activation='tanh', w_init='auto', uniform=False, gain=1, zero_bias=True, bias=True) *(bases: BaseLayer)*` | LunarLearn/nn/layers/rnncell.py:10 |
| `ConvLSTMCell` | class | `class ConvLSTMCell(hidden_channels: int, kernel_size: int \| tuple=3, padding: int \| str='same', bias: bool=True) *(bases: BaseLayer)*` | LunarLearn/nn/layers/convlstm_cell.py:8 |
| `ConvLSTM` | class | `class ConvLSTM(hidden_channels: int, kernel_size: int \| tuple=3, padding: int \| str='same', bias: bool=True, return_sequences: bool=False, stateful: bool=False, recurrent_keep_prob: float=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/layers/convlstm.py:9 |

#### `LunarLearn.nn.loss`
<sub>LunarLearn/nn/loss/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BaseLoss` | class | `class BaseLoss` | LunarLearn/nn/loss/loss.py:7 |
| `BinaryCrossEntropy` | class | `class BinaryCrossEntropy(eps: float=1e-08) *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:25 |
| `BinaryCrossEntropyWithLogits` | class | `class BinaryCrossEntropyWithLogits *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:20 |
| `BinaryCrossEntropyDice` | class | `class BinaryCrossEntropyDice *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:15 |
| `CosineSimilarity` | class | `class CosineSimilarity(eps: float=1e-08) *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:33 |
| `CrossEntropy` | class | `class CrossEntropy(axis: int=-1, eps: float=1e-08) *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:63 |
| `Focal` | class | `class Focal(alpha: float=1.0, gamma: float=2.0) *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:101 |
| `Huber` | class | `class Huber(delta: float=1.0) *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:134 |
| `KLDivergence` | class | `class KLDivergence(eps: float=1e-08) *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:175 |
| `MeanAbsoluteError` | class | `class MeanAbsoluteError *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:202 |
| `MeanSquaredError` | class | `class MeanSquaredError *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:226 |
| `Triplet` | class | `class Triplet(margin: float=0.2, eps: float=1e-08) *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:250 |
| `Dice` | class | `class Dice(smooth: float=1.0) *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:93 |
| `YOLOLoss` | class | `class YOLOLoss(anchors_per_scale, strides, num_classes, img_size, lambda_box=1.0, lambda_obj=1.0, lambda_cls=1.0) *(bases: BaseLoss)*` | LunarLearn/nn/loss/loss.py:282 |

#### `LunarLearn.nn.normalization`
<sub>LunarLearn/nn/normalization/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `SpectralNorm` | class | `class SpectralNorm(param: Parameter, dim=0, n_iter=1, epsilon=1e-12) *(bases: Stateful)*` | LunarLearn/nn/normalization/spectralnorm.py:8 |
| `WeightNorm` | class | `class WeightNorm(param: Parameter, dim=0, epsilon=1e-08) *(bases: Stateful)*` | LunarLearn/nn/normalization/weightnorm.py:8 |

#### `LunarLearn.nn.regularizers`
<sub>LunarLearn/nn/regularizers/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BaseRegularizer` | class | `class BaseRegularizer(combine_mode='override') *(bases: Stateful)*` | LunarLearn/nn/regularizers/base_regularizer.py:8 |
| `ActivationHook` | class | `class ActivationHook(func) *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/activation_hook.py:4 |
| `Activity` | class | `class Activity(lam=0.0001, mode='l1', combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/activity.py:4 |
| `CompositeRegularizer` | class | `class CompositeRegularizer(regularizers, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/composite.py:5 |
| `Contractive` | class | `class Contractive(lam=0.0001, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/contractive.py:8 |
| `ElasticNet` | class | `class ElasticNet(lam1=0.0001, lam2=0.0001, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/elasticnet.py:3 |
| `FisherLogit` | class | `class FisherLogit(lam: float=0.0001, attr: str='A', reduce: str='mean') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/fisher_logit_trace.py:8 |
| `GradientHook` | class | `class GradientHook(func, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/gradient_hook.py:3 |
| `GroupLasso` | class | `class GroupLasso(func, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/group_lasso.py:3 |
| `HessianTrace` | class | `class HessianTrace(lam: float=0.0001, epsilon: float=0.001, probes: int=1, with_layer: bool=True) *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/hessian_trace.py:8 |
| `InformationBottleneck` | class | `class InformationBottleneck(lam=0.0001, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/information_bottleneck.py:7 |
| `Jacobian` | class | `class Jacobian(lam=0.001, num_samples=None, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/jacobian.py:8 |
| `L1` | class | `class L1(lam=0.0001, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/l1.py:7 |
| `L2` | class | `class L2(lam=0.0001, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/l2.py:7 |
| `MaxNorm` | class | `class MaxNorm(max_norm=3.0, axis=0, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/maxnorm.py:7 |
| `Noise` | class | `class Noise(lam=0.001, sigma=0.1, mode='consistency', combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/noise.py:8 |
| `NuclearNorm` | class | `class NuclearNorm(lam=0.0001, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/nuclearnorm.py:7 |
| `Orthogonal` | class | `class Orthogonal(lam=0.0001, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/orthogonal.py:7 |
| `SharpnessAware` | class | `class SharpnessAware(lam: float=0.0001, with_layer: bool=True, detach: bool=True) *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/sharpness_aware.py:9 |
| `SpectralNorm` | class | `class SpectralNorm(lam=0.0001, n_iter=1, combine_mode='override') *(bases: BaseRegularizer)*` | LunarLearn/nn/regularizers/spectralnorm.py:7 |

#### `LunarLearn.nn.resblocks`
<sub>LunarLearn/nn/resblocks/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BaseResBlock` | class | `class BaseResBlock(filters, strides=1, norm_layer=None, activation='relu', use_shortcut=True) *(bases: BaseLayer)*` | LunarLearn/nn/resblocks/base_resblock.py:4 |
| `BasicResBlock` | class | `class BasicResBlock(filters, strides=1, norm_layer=BatchNorm2D, activation='relu') *(bases: BaseResBlock)*` | LunarLearn/nn/resblocks/basic_resblock.py:5 |
| `BottleneckResBlock` | class | `class BottleneckResBlock(filters, strides=1, norm_layer=BatchNorm2D, activation='relu', expansion=4) *(bases: BaseResBlock)*` | LunarLearn/nn/resblocks/bottleneck_resblock.py:5 |
| `PreActResBlock` | class | `class PreActResBlock(filters, strides=1, norm_layer=BatchNorm2D, activation='relu') *(bases: BaseResBlock)*` | LunarLearn/nn/resblocks/preact_resblock.py:10 |
| `ResNeXtBlock` | class | `class ResNeXtBlock(filters, groups=32, bottleneck_ratio=4, strides=1, norm_layer=BatchNorm2D, activation='relu') *(bases: BaseResBlock)*` | LunarLearn/nn/resblocks/resnext_block.py:10 |
| `SEResBlock` | class | `class SEResBlock(filters, reduction=16, strides=1, norm_layer=BatchNorm2D, activation='relu') *(bases: BaseResBlock)*` | LunarLearn/nn/resblocks/seres_block.py:10 |
| `WideResBlock` | class | `class WideResBlock(filters, widen_factor=2, strides=1, norm_layer=BatchNorm2D, activation='relu') *(bases: BaseResBlock)*` | LunarLearn/nn/resblocks/wide_resblock.py:5 |

#### `LunarLearn.nn.inception`
<sub>LunarLearn/nn/inception/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `Inception` | class | `class Inception(*branches, axis=1) *(bases: BaseLayer)*` | LunarLearn/nn/inception/inception.py:6 |
| `InceptionBranch` | **BROKEN** | target module `LunarLearn.nn.inception.inception_branch` does not exist | LunarLearn/nn/inception/__init__.py:2 |
| `InceptionResNetBlock` | class | `class InceptionResNetBlock(f_1x1, f_3x3_reduce, f_3x3, f_5x5_reduce, f_5x5, scale=0.1, norm_layer=BatchNorm2D, activation='relu') *(bases: Inception)*` | LunarLearn/nn/inception/inception_resnet_block.py:7 |
| `InceptionResNeXtBlock` | class | `class InceptionResNeXtBlock(f_1x1, f_3x3_reduce, f_3x3, cardinality=32, scale=0.1, norm_layer=BatchNorm2D, activation='relu') *(bases: Inception)*` | LunarLearn/nn/inception/inception_resnext_block.py:7 |
| `InceptionV1Block` | class | `class InceptionV1Block(f_1x1: int, f_3x3_reduce: int, f_3x3: int, f_5x5_reduce: int, f_5x5: int, f_pool_proj: int, pool_type: str='max', norm_layer=BatchNorm2D, activation: str='relu', bias=True, axis=1) *(bases: Inception)*` | LunarLearn/nn/inception/inception_v1_block.py:6 |
| `InceptionV2Block` | class | `class InceptionV2Block(f_1x1, f_3x3_reduce, f_3x3_1, f_3x3_2, f_5x5_reduce, f_5x5_1, f_5x5_2, f_pool_proj, pool_type='max', norm_layer=BatchNorm2D, activation='relu') *(bases: Inception)*` | LunarLearn/nn/inception/inception_v2_block.py:5 |

#### `LunarLearn.nn.deepsupervision`
<sub>LunarLearn/nn/deepsupervision/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `DeepSupervision` | class | `class DeepSupervision(global_weight=1.0, global_scheduler=None)` | LunarLearn/nn/deepsupervision/deepsupervision.py:1 |
| `AuxiliaryClassifier` | class | `class AuxiliaryClassifier(level, head, loss_fn, weight=1.0, scheduler=None)` | LunarLearn/nn/deepsupervision/auxiliary_classifier.py:7 |

#### `LunarLearn.nn.gans`
<sub>LunarLearn/nn/gans/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `Generator` | class | `class Generator(channels=3, base=64) *(bases: Module)*` | LunarLearn/nn/gans/gan.py:11 |
| `Discriminator` | class | `class Discriminator(base=64) *(bases: Module)*` | LunarLearn/nn/gans/gan.py:27 |
| `GAN` | class | `class GAN(generator, discriminator, g_opt, d_opt, loss='vanilla', mode_gp='r1', gamma_gp=10.0, use_ema=True, ema_decay=0.999)` | LunarLearn/nn/gans/gan.py:43 |
| `GANLoss` | class | `class GANLoss(mode='vanilla') *(bases: BaseLoss)*` | LunarLearn/nn/gans/ganloss.py:12 |
| `vanilla` | function | `def vanilla(d_real, d_fake)` | LunarLearn/nn/gans/utils.py:7 |
| `lsgan` | function | `def lsgan(d_real, d_fake)` | LunarLearn/nn/gans/utils.py:14 |
| `hinge` | function | `def hinge(d_real, d_fake)` | LunarLearn/nn/gans/utils.py:21 |
| `wasserstein` | function | `def wasserstein(d_real, d_fake)` | LunarLearn/nn/gans/utils.py:28 |
| `sample_noise` | function | `def sample_noise(batch_size: int, z_dim: int, truncation: float=1.0, distribution: str='normal', dtype=DTYPE)` | LunarLearn/nn/gans/utils.py:33 |
| `standard_penalty` | function | `def standard_penalty(disc, real, fake, gamma=10.0, enable_amp=True)` | LunarLearn/nn/gans/utils.py:57 |
| `r1_penalty` | function | `def r1_penalty(disc, real, gamma=10.0, enable_amp=True)` | LunarLearn/nn/gans/utils.py:78 |
| `gradient_penalty` | function | `def gradient_penalty(disc, real, fake=None, gamma=10.0, mode='r1', enable_amp=True)` | LunarLearn/nn/gans/utils.py:91 |

#### `LunarLearn.nn.transformer`
<sub>LunarLearn/nn/transformer/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `attention` | submodule | re-exported subpackage/module `LunarLearn.nn.transformer.attention` | LunarLearn/nn/transformer/__init__.py:1 |
| `DecoderBlock` | class | `class DecoderBlock(d_model, n_heads, n_kv_heads=None, pos_mode=None, att1_keep_prob=1.0, att2_keep_prob=1.0, ff_layer1_nodes=2048, ff_layer2_nodes=512, ff_activation='relu', ff_keep_prob=1.0, attention=ScaledDotProductAttention, norm=LayerNorm, norm_position='post', res_scale=1.0, use_cross_attn=True) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/decoder_block.py:6 |
| `EncoderBlock` | class | `class EncoderBlock(d_model, n_heads, pos_mode=None, att_keep_prob=1.0, ff_layer1_nodes=2048, ff_layer2_nodes=512, ff_activation='relu', ff_keep_prob=1.0, attention=ScaledDotProductAttention, norm=LayerNorm, norm_position='post', res_scale=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/encoder_block.py:6 |
| `FeedForward` | class | `class FeedForward(layer1_nodes, layer2_nodes, activation='relu', keep_prob=0.9) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/feedforward.py:4 |
| `MultiHeadAttention` | class | `class MultiHeadAttention(d_model, num_heads, n_kv_heads=None, attention=ScaledDotProductAttention, pos_mode='sinusoidal', keep_prob=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/multihead_attention.py:10 |
| `SwinBlock` | class | `class SwinBlock(dim, num_heads, window_size=7, shift_size=0, norm_layer=LayerNorm) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/swin_block.py:8 |
| `SwinTransformer` | class | `class SwinTransformer(patch_size=4, n_classes=1000, embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7, mlp_ratio=4.0, keep_prob=1.0, norm_layer=LayerNorm, use_head=True) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/swin_transformer.py:7 |
| `Transformer` | class | `class Transformer(d_model=512, n_heads=8, n_kv_heads=None, vocab_size=32000, padding_idx=None, max_len=512, pos_mode='learnable', n_enc_layers=6, n_dec_layers=6, ff_dim=2048, ff_activation='relu', keep_prob=1.0, attention=ScaledDotProductAttention, norm=LayerNorm, norm_position='post', enc_share_weights=False, use_output_head=False, encoder_only=False, decoder_only=False, res_scale=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/transformer.py:12 |
| `VisionTransformer` | class | `class VisionTransformer(img_size=224, patch_size=16, n_classes=1000, d_model=768, n_heads=12, pos_mode='learnable', n_layers=12, ff_dim=3072, ff_activation='relu', keep_prob=1, attention=ScaledDotProductAttention, norm=LayerNorm, norm_position='post', enc_share_weights=False, use_output_head=False, res_scale=1.0, distillation=False) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/vit.py:6 |

#### `LunarLearn.nn.transformer.attention`
<sub>LunarLearn/nn/transformer/attention/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `FlashAttentionLike` | class | `class FlashAttentionLike(keep_prob=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/attention/flash_attention_like.py:8 |
| `LinearAttention` | class | `class LinearAttention(feature_map='elu', keep_prob=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/attention/linear_attention.py:7 |
| `LocalAttention` | class | `class LocalAttention(window_size=64, keep_prob=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/attention/local_attention.py:8 |
| `ScaledDotProductAttention` | class | `class ScaledDotProductAttention(keep_prob=1.0) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/attention/scaled_dot_product_attention.py:8 |
| `CausalScaledDotProductAttention` | class | `class CausalScaledDotProductAttention *(bases: ScaledDotProductAttention)*` | LunarLearn/nn/transformer/attention/causal_scaled_dot_product_attention.py:8 |
| `WindowAttention` | class | `class WindowAttention(dim, num_heads, window_size=7) *(bases: BaseLayer)*` | LunarLearn/nn/transformer/attention/window_attention.py:9 |

#### `LunarLearn.nn.optim`
<sub>LunarLearn/nn/optim/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `lr_finder` | submodule | re-exported subpackage/module `LunarLearn.nn.optim.lr_finder` | LunarLearn/nn/optim/__init__.py:1 |
| `optimizers` | submodule | re-exported subpackage/module `LunarLearn.nn.optim.optimizers` | LunarLearn/nn/optim/__init__.py:2 |
| `schedulers` | submodule | re-exported subpackage/module `LunarLearn.nn.optim.schedulers` | LunarLearn/nn/optim/__init__.py:3 |

#### `LunarLearn.nn.optim.optimizers`
<sub>LunarLearn/nn/optim/optimizers/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BaseOptimizer` | class | `class BaseOptimizer(learning_rate) *(bases: Stateful)*` | LunarLearn/nn/optim/optimizers/base_optimizer.py:9 |
| `AdaBound` | class | `class AdaBound(learning_rate=0.001, final_lr=0.1, beta1=0.9, beta2=0.999, gamma=0.001, epsilon=1e-08) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/adabound.py:7 |
| `AdaDelta` | class | `class AdaDelta(learning_rate=1.0, rho=0.95, epsilon=1e-08) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/adadelta.py:7 |
| `AdaFactor` | class | `class AdaFactor(learning_rate=0.001, beta2=0.999, epsilon=1e-08, relative_step=True) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/adafactor.py:7 |
| `AdaGrad` | class | `class AdaGrad(learning_rate=0.001, epsilon=1e-08) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/adagrad.py:7 |
| `Adam` | class | `class Adam(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/adam.py:7 |
| `AdamW` | class | `class AdamW(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08, weight_decay=0.01) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/adamw.py:7 |
| `Adan` | class | `class Adan(learning_rate=0.001, beta1=0.98, beta2=0.92, beta3=0.99, epsilon=1e-08, weight_decay=0.0) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/adan.py:7 |
| `AdaNorm` | class | `class AdaNorm(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08, use_plus=False, rms_beta=0.95, bias_correction=True) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/adanorm.py:7 |
| `LAMB` | class | `class LAMB(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-06) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/lamb.py:7 |
| `Lion` | class | `class Lion(learning_rate=0.01, beta1=0.9, beta2=0.99) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/lion.py:7 |
| `Muon` | class | `class Muon(learning_rate=0.001, beta1=0.9, beta2=0.999, damping=1e-05, epsilon=1e-08) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/muon.py:7 |
| `Nadam` | class | `class Nadam(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/nadam.py:7 |
| `QHAdam` | class | `class QHAdam(learning_rate=0.001, beta1=0.9, beta2=0.999, nu1=0.7, nu2=1.0, epsilon=1e-08) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/qhadam.py:7 |
| `QHAdamW` | class | `class QHAdamW(learning_rate=0.001, beta1=0.95, beta2=0.999, nu1=0.7, nu2=1.0, epsilon=1e-08, weight_decay=0.01) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/qhadamw.py:7 |
| `RAdam` | class | `class RAdam(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/radam.py:7 |
| `RAdamW` | class | `class RAdamW(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08, weight_decay=0.01) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/radamw.py:7 |
| `Ranger` | class | `class Ranger(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08, k=6, alpha=0.5) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/ranger.py:7 |
| `Ranger21` | class | `class Ranger21(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08, weight_decay=0.01, k=6, alpha=0.5, ema_decay=0.999, use_gc=True, use_radam=True, use_norm_loss=True, use_ema=True, use_clip=True, clip_value=1.0, clip_norm=None) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/ranger21.py:7 |
| `RMSProp` | class | `class RMSProp(learning_rate=0.001, beta=0.9, epsilon=1e-08, weight_decay=0.0) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/rmsprop.py:7 |
| `SGDMomentum` | class | `class SGDMomentum(learning_rate=0.01, beta=0.9) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/sgd_momentum.py:7 |
| `SGD` | class | `class SGD(learning_rate=0.01) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/sgd.py:7 |
| `Shampoo` | class | `class Shampoo(learning_rate=0.001, beta=0.9, epsilon=1e-12, update_freq=10, graft='adam', beta2=0.999) *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/shampoo.py:7 |
| `Sophia` | class | `class Sophia(learning_rate=0.001, beta1=0.965, beta2=0.99, rho=0.04, epsilon=1e-08, mode='G') *(bases: BaseOptimizer)*` | LunarLearn/nn/optim/optimizers/sophia.py:7 |

#### `LunarLearn.nn.optim.schedulers`
<sub>LunarLearn/nn/optim/schedulers/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BaseScheduler` | class | `class BaseScheduler(target, attr_name: str, mode='epoch') *(bases: Stateful)*` | LunarLearn/nn/optim/schedulers/base_scheduler.py:7 |
| `AdaS` | class | `class AdaS(target, attr_name: str, min_value=1e-05, max_value=0.01, patience=3, factor_down=0.5, factor_up=1.1, mode='epoch') *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/adas.py:7 |
| `CosineAnnealing` | class | `class CosineAnnealing(target, attr_name: str, max_epochs, min_value=0.0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/cosine_annealing.py:7 |
| `CosinePowerAnnealing` | class | `class CosinePowerAnnealing(target, attr_name: str, max_epochs, min_value=0.0, power=1.0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/cosine_power_annealing.py:8 |
| `CyclicLR` | **BROKEN** | target module `cyclic_lr` does not exist | LunarLearn/nn/optim/schedulers/__init__.py:6 |
| `ExponentialDecay` | class | `class ExponentialDecay(target, attr_name: str, decay_rate=None, decay_constant=None) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/exponential_decay.py:7 |
| `ExponentialWarmup` | class | `class ExponentialWarmup(target, attr_name, warmup_epochs, max_epochs=None, min_value=0.0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/exponential_warmup.py:7 |
| `FixedStep` | class | `class FixedStep(target, attr_name: str, milestone, decay_rate) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/fixedstep.py:7 |
| `FlatAnnealing` | class | `class FlatAnnealing(target, attr_name: str, max_epochs, flat_fraction=0.3, min_value=0.0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/flat_annealing.py:7 |
| `GradualWarmup` | class | `class GradualWarmup(target, attr_name: str, warmup_epochs, multiplier=1.0, after_scheduler=None) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/gradual_warmup.py:7 |
| `LinearWarmup` | class | `class LinearWarmup(target, attr_name: str, warmup_epochs, total_epochs, min_value=0.0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/linear_warmup.py:7 |
| `MultiStep` | class | `class MultiStep(target, attr_name: str, milestones, decay_rate) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/multistep.py:7 |
| `NoamWarmCosine` | class | `class NoamWarmCosine(target, attr_name: str, model_dim, warmup_steps=4000, max_steps=100000, min_value=0.0, factor=1.0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/noam_warm_cosine.py:8 |
| `Noam` | class | `class Noam(target, attr_name: str, model_dim, warmup_steps=4000, factor=1.0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/noam.py:8 |
| `OneCycleLR` | class | `class OneCycleLR(target, attr_name: str, max_value, total_steps, pct_start=0.3, div_factor=25.0, final_div_factor=10000.0, max_momentum=0.95, min_momentum=0.85) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/onecycle_lr.py:8 |
| `PolynomialDecay` | class | `class PolynomialDecay(target, attr_name: str, max_epochs, power=1.0, end_value=0.0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/polynomial_decay.py:7 |
| `ReduceLROnPlateau` | class | `class ReduceLROnPlateau(target, attr_name: str, mode='min', factor=0.1, patience=10, min_value=1e-06, threshold=0.0001, cooldown=0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/reduce_lr_on_plateau.py:7 |
| `SlantedTriangularLR` | class | `class SlantedTriangularLR(target, attr_name: str, max_epochs, cut_frac=0.1, ratio=32) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/slanted_triangular_lr.py:8 |
| `StepBased` | class | `class StepBased(target, attr_name: str, milestone, decay_rate) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/step_based.py:7 |
| `TanhDecay` | class | `class TanhDecay(target, attr_name: str, max_epochs, min_value=0.0, alpha=5.0, reverse=False) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/tanh_decay.py:8 |
| `TimeBased` | class | `class TimeBased(target, attr_name: str, decay_rate) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/time_based.py:7 |
| `WarmCosineAnnealing` | class | `class WarmCosineAnnealing(target, attr_name: str, warmup_epochs, max_epochs, min_value=0.0) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/warm_cosine_annealing.py:7 |
| `WarmRestartsCosineAnnealing` | class | `class WarmRestartsCosineAnnealing(target, attr_name: str, min_value, max_value, milestone, multiplier=1) *(bases: BaseScheduler)*` | LunarLearn/nn/optim/schedulers/warm_restarts_cosine_annealing.py:7 |

#### `LunarLearn.nn.optim.lr_finder`
<sub>LunarLearn/nn/optim/lr_finder/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `LRFinder` | class | `class LRFinder(model, optimizer, loss_fn, loader, lr_min=1e-08, lr_max=1, num_iters=None, with_amp=True, beta=0.98, increase_threshold=5.0, check_grad=True, grad_increase_threshold=10.0)` | LunarLearn/nn/optim/lr_finder/lr_finder.py:9 |

#### `LunarLearn.train`
<sub>LunarLearn/train/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `Trainer` | class | `class Trainer(model, optimizer, loss_fn)` | LunarLearn/train/trainer.py:6 |
| `callbacks` | submodule | re-exported subpackage/module `LunarLearn.train.callbacks` | LunarLearn/train/__init__.py:3 |
| `finetuning` | submodule | re-exported subpackage/module `LunarLearn.train.finetuning` | LunarLearn/train/__init__.py:4 |
| `freezemanager` | submodule | re-exported subpackage/module `LunarLearn.train.freezemanager` | LunarLearn/train/__init__.py:5 |
| `gradient_processor` | submodule | re-exported subpackage/module `LunarLearn.train.gradient_processor` | LunarLearn/train/__init__.py:6 |
| `models` | submodule | re-exported subpackage/module `LunarLearn.train.models` | LunarLearn/train/__init__.py:7 |
| `scheduler_manager` | submodule | re-exported subpackage/module `LunarLearn.train.scheduler_manager` | LunarLearn/train/__init__.py:8 |
| `utils` | submodule | re-exported subpackage/module `LunarLearn.train.utils` | LunarLearn/train/__init__.py:9 |

#### `LunarLearn.train.callbacks`
<sub>LunarLearn/train/callbacks/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `EarlyStopping` | class | `class EarlyStopping(monitor='val_loss', mode='min', patience=5, min_delta=0.0, restore_best_weights=True)` | LunarLearn/train/callbacks/early_stopping.py:1 |
| `GradientChecker` | **BROKEN** | listed in `__all__` but never imported into the package | LunarLearn/train/callbacks/__init__.py |
| `ModelCheckpoint` | class | `class ModelCheckpoint(filepath, monitor='val_loss', mode='min', save_best_only=True, period=1)` | LunarLearn/train/callbacks/model_checkpoint.py:3 |

#### `LunarLearn.train.metrics`
<sub>LunarLearn/train/metrics/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BaseMetric` | class | `class BaseMetric(expect_vector=False) *(bases: ABC)*` | LunarLearn/train/metrics/basemetric.py:6 |
| `Accuracy` | class | `class Accuracy(threshold: float=0.5, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/accuracy.py:7 |
| `Auprc` | class | `class Auprc(eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/auprc.py:7 |
| `Auroc` | class | `class Auroc(eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/auroc.py:7 |
| `BLEU` | class | `class BLEU(max_n: int=4, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/bleu.py:9 |
| `BoxIoU` | class | `class BoxIoU(eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/box_iou.py:9 |
| `CorpusBLEU` | class | `class CorpusBLEU(max_n: int=4, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/corpus_bleu.py:10 |
| `CorpusRougeLMultiRef` | class | `class CorpusRougeLMultiRef(beta: float=1.2, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/corpus_rouge_l_multi_ref.py:9 |
| `CorpusRougeL` | class | `class CorpusRougeL(beta: float=1.2, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/corpus_rouge_l.py:8 |
| `DiceCoefficient` | class | `class DiceCoefficient(threshold: float=0.5, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/dice_coefficient.py:8 |
| `F1_score` | class | `class F1_score(threshold: float=0.5, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/f1_score.py:7 |
| `FID` | class | `class FID(eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/fid.py:9 |
| `InceptionScoreSplit` | class | `class InceptionScoreSplit(num_splits: int=10, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/inception_score_split.py:9 |
| `InceptionScore` | class | `class InceptionScore(eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/inception_score.py:8 |
| `IoU` | class | `class IoU(threshold: float=0.5, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/iou.py:8 |
| `MAE` | class | `class MAE() *(bases: BaseMetric)*` | LunarLearn/train/metrics/mae.py:5 |
| `MeanAveragePrecision` | class | `class MeanAveragePrecision(num_classes: int, iou_threshold: float=0.5, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/mean_average_precision.py:10 |
| `MSE` | class | `class MSE() *(bases: BaseMetric)*` | LunarLearn/train/metrics/mse.py:5 |
| `Perplexity` | class | `class Perplexity(eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/perplexity.py:9 |
| `Precision` | class | `class Precision(threshold: float=0.5, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/precision.py:8 |
| `R2Score` | class | `class R2Score(eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/r2_score.py:8 |
| `Recall` | class | `class Recall(threshold: float=0.5, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/recall.py:8 |
| `RMSE` | class | `class RMSE() *(bases: BaseMetric)*` | LunarLearn/train/metrics/rmse.py:5 |
| `RougeL` | class | `class RougeL(beta: float=1.2, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/rouge_l.py:9 |
| `SSIM` | class | `class SSIM(data_range: float=1.0, kernel_size: int=11, sigma: float=1.5, eps: float=1e-12) *(bases: BaseMetric)*` | LunarLearn/train/metrics/ssim.py:9 |
| `TopKAccuracy` | class | `class TopKAccuracy(k: int=5) *(bases: BaseMetric)*` | LunarLearn/train/metrics/top_k_accuracy.py:7 |
| `true_positive` | function | `def true_positive(preds: Tensor, targets: Tensor, threshold: float=0.5)` | LunarLearn/train/metrics/utils.py:7 |
| `true_negative` | function | `def true_negative(preds: Tensor, targets: Tensor, threshold: float=0.5)` | LunarLearn/train/metrics/utils.py:44 |
| `false_positive` | function | `def false_positive(preds: Tensor, targets: Tensor, threshold: float=0.5)` | LunarLearn/train/metrics/utils.py:80 |
| `false_negative` | function | `def false_negative(preds: Tensor, targets: Tensor, threshold: float=0.5)` | LunarLearn/train/metrics/utils.py:116 |
| `_binary_auroc` | function | `def _binary_auroc(scores, labels, eps=1e-12)` | LunarLearn/train/metrics/utils.py:152 |
| `_binary_auprc` | function | `def _binary_auprc(scores, labels, eps=1e-12)` | LunarLearn/train/metrics/utils.py:174 |
| `_count_ngrams` | function | `def _count_ngrams(tokens: Tensor, n: int)` | LunarLearn/train/metrics/utils.py:201 |
| `_modified_precision` | function | `def _modified_precision(preds: Tensor, targets: Tensor, n: int)` | LunarLearn/train/metrics/utils.py:209 |
| `_lcs_length` | function | `def _lcs_length(a: Tensor, b: Tensor)` | LunarLearn/train/metrics/utils.py:226 |
| `_activation_stats` | function | `def _activation_stats(acts: Tensor, eps: float=1e-06)` | LunarLearn/train/metrics/utils.py:245 |
| `_matrix_sqrt` | function | `def _matrix_sqrt(mat: xp.ndarray, eps: float=1e-06) -> xp.ndarray` | LunarLearn/train/metrics/utils.py:269 |
| `_gaussian_filter` | function | `def _gaussian_filter(img, size: int, sigma: float)` | LunarLearn/train/metrics/utils.py:292 |
| `_gaussian_kernel` | function | `def _gaussian_kernel(size: int, sigma: float)` | LunarLearn/train/metrics/utils.py:285 |
| `_inception_score_split` | function | `def _inception_score_split(logits: Tensor, num_splits: int=10, eps: float=1e-12) -> Tuple[float, float, xp.ndarray]` | LunarLearn/train/metrics/utils.py:302 |
| `_box_iou` | function | `def _box_iou(boxes1: Tensor, boxes2: Tensor, eps: float=1e-12)` | LunarLearn/train/metrics/utils.py:356 |
| `_mean_average_precision` | function | `def _mean_average_precision(pred_boxes: List[Tensor], pred_scores: List[Tensor], pred_labels: List[Tensor], gt_boxes: List[Tensor], gt_labels: List[Tensor], num_classes: int, iou_threshold: float=0.5, eps: float=1e-12) -> Tuple[float, xp.ndarray]` | LunarLearn/train/metrics/utils.py:386 |

#### `LunarLearn.train.finetuning`
<sub>LunarLearn/train/finetuning/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `Adapter` | class | `class Adapter(layer, d_model, bottleneck=64, keep_prob=1.0) *(bases: BaseLayer)*` | LunarLearn/train/finetuning/adapter.py:5 |
| `add_adapter` | function | `def add_adapter(model, d_model: int, bottleneck: int=64, keep_prob: float=1.0, target_modules: list=['mhattention', 'self_attn', 'cross_attn', 'feedforward'])` | LunarLearn/train/finetuning/adapter.py:23 |
| `apply_bitfit` | function | `def apply_bitfit(model)` | LunarLearn/train/finetuning/bitfit.py:1 |
| `Head` | class | `class Head() *(bases: BaseLayer)*` | LunarLearn/train/finetuning/head.py:3 |
| `add_head` | function | `def add_head(model)` | LunarLearn/train/finetuning/head.py:7 |
| `LoRAParameter` | class | `class LoRAParameter(param: Parameter, rank: int=8, alpha: float=16.0, keep_prob: float=1.0) *(bases: Parameter)*` | LunarLearn/train/finetuning/lora.py:8 |
| `apply_lora` | function | `def apply_lora(model, rank: int=8, alpha: float=16.0, target_attributes: list=['Wq', 'Wk', 'Wv', 'Wo'], keep_prob: float=1.0)` | LunarLearn/train/finetuning/lora.py:87 |
| `PromptEmbedding` | class | `class PromptEmbedding(layer, n_tokens, d_model) *(bases: BaseLayer)*` | LunarLearn/train/finetuning/prompt.py:7 |
| `add_prompt` | function | `def add_prompt(model, n_tokens, d_model)` | LunarLearn/train/finetuning/prompt.py:21 |

#### `LunarLearn.train.freezemanager`
<sub>LunarLearn/train/freezemanager/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `FreezeManager` | class | `class FreezeManager(model)` | LunarLearn/train/freezemanager/freezemanager.py:1 |

#### `LunarLearn.train.gradient_processor`
<sub>LunarLearn/train/gradient_processor/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `GradientProcessor` | class | `class GradientProcessor(options: dict)` | LunarLearn/train/gradient_processor/gradient_processor.py:9 |

#### `LunarLearn.train.scheduler_manager`
<sub>LunarLearn/train/scheduler_manager/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `SchedulerManager` | class | `class SchedulerManager(model=None, optimizer=None, deep_supervision=None)` | LunarLearn/train/scheduler_manager/scheduler_manager.py:1 |

#### `LunarLearn.train.utils`
<sub>LunarLearn/train/utils/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `accuracy` | function | `def accuracy(preds: Tensor, targets: Tensor, threshold: float=0.5) -> float` | LunarLearn/train/utils/utils.py:3 |

#### `LunarLearn.train.models.vision`
<sub>LunarLearn/train/models/vision/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `AlexNet` | class | `class AlexNet(num_classes=1000, use_norm=False, keep_prob=0.5, activation='relu', final_activation=None, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/vision/alexnet.py:37 |
| `ConvNeXt` | class | `class ConvNeXt(in_channels=3, num_classes=1000, depths=(3, 3, 9, 3), dims=(96, 192, 384, 768), keep_prob_dp=1.0, layer_scale_init_value=1e-06, activation='gelu', head_keep_prob=0.8, final_activation=None, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/vision/convnext.py:90 |
| `ConvNeXtTiny` | class | `class ConvNeXtTiny(num_classes=1000, pretrained=False, **kwargs) *(bases: ConvNeXt)*` | LunarLearn/train/models/vision/convnext.py:171 |
| `ConvNeXtSmall` | class | `class ConvNeXtSmall(num_classes=1000, pretrained=False, **kwargs) *(bases: ConvNeXt)*` | LunarLearn/train/models/vision/convnext.py:184 |
| `ConvNeXtBase` | class | `class ConvNeXtBase(num_classes=1000, pretrained=False, **kwargs) *(bases: ConvNeXt)*` | LunarLearn/train/models/vision/convnext.py:197 |
| `ConvNeXtLarge` | class | `class ConvNeXtLarge(num_classes=1000, pretrained=False, **kwargs) *(bases: ConvNeXt)*` | LunarLearn/train/models/vision/convnext.py:210 |
| `ConvNeXtXLarge` | class | `class ConvNeXtXLarge(num_classes=1000, pretrained=False, **kwargs) *(bases: ConvNeXt)*` | LunarLearn/train/models/vision/convnext.py:223 |
| `DeiT` | class | `class DeiT(img_size=224, patch_size=16, n_classes=1000, d_model=768, n_heads=12, n_layers=12, ff_dim=None, distillation=False, pretrained=False, **kwargs) *(bases: Module)*` | LunarLearn/train/models/vision/deit.py:7 |
| `DeiTTiny` | class | `class DeiTTiny(patch_size=16, n_classes=1000, distillation=False, pretrained=False) *(bases: DeiT)*` | LunarLearn/train/models/vision/deit.py:39 |
| `DeiTSmall` | class | `class DeiTSmall(patch_size=16, n_classes=1000, distillation=False, pretrained=False) *(bases: DeiT)*` | LunarLearn/train/models/vision/deit.py:49 |
| `DeiTBase` | class | `class DeiTBase(patch_size=16, n_classes=1000, distillation=True, pretrained=False) *(bases: DeiT)*` | LunarLearn/train/models/vision/deit.py:59 |
| `DINO` | class | `class DINO(d_model: int, n_heads: int, n_layers: int, out_dim: int=65536, hidden_dim: int=2048, bottleneck_dim: int=256, momentum: float=0.996, center_momentum: float=0.9, temperature: float=0.1, use_multi_crop: bool=False, pretrained: bool=False) *(bases: Module)*` | LunarLearn/train/models/vision/dino.py:34 |
| `DINO_VIT_Tiny` | class | `class DINO_VIT_Tiny(pretrained=False) *(bases: DINO)*` | LunarLearn/train/models/vision/dino.py:107 |
| `DINO_VIT_Small` | class | `class DINO_VIT_Small(pretrained=False) *(bases: DINO)*` | LunarLearn/train/models/vision/dino.py:115 |
| `DINO_VIT_Base` | class | `class DINO_VIT_Base(pretrained=False) *(bases: DINO)*` | LunarLearn/train/models/vision/dino.py:123 |
| `EfficientNet` | class | `class EfficientNet(num_classes=1000, width_mult=1.0, depth_mult=1.0, keep_prob=0.8, keep_prob_dp=0.8, norm_layer=BatchNorm2D, activation='swish', final_activation=None, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/vision/efficientnet.py:102 |
| `EfficientNetB0` | class | `class EfficientNetB0(num_classes=1000, pretrained=False, **kwargs) *(bases: EfficientNet)*` | LunarLearn/train/models/vision/efficientnet.py:224 |
| `EfficientNetB1` | class | `class EfficientNetB1(num_classes=1000, pretrained=False, **kwargs) *(bases: EfficientNet)*` | LunarLearn/train/models/vision/efficientnet.py:233 |
| `EfficientNetB2` | class | `class EfficientNetB2(num_classes=1000, pretrained=False, **kwargs) *(bases: EfficientNet)*` | LunarLearn/train/models/vision/efficientnet.py:242 |
| `EfficientNetB3` | class | `class EfficientNetB3(num_classes=1000, pretrained=False, **kwargs) *(bases: EfficientNet)*` | LunarLearn/train/models/vision/efficientnet.py:251 |
| `EfficientNetB4` | class | `class EfficientNetB4(num_classes=1000, pretrained=False, **kwargs) *(bases: EfficientNet)*` | LunarLearn/train/models/vision/efficientnet.py:260 |
| `EfficientNetB5` | class | `class EfficientNetB5(num_classes=1000, pretrained=False, **kwargs) *(bases: EfficientNet)*` | LunarLearn/train/models/vision/efficientnet.py:269 |
| `EfficientNetB6` | class | `class EfficientNetB6(num_classes=1000, pretrained=False, **kwargs) *(bases: EfficientNet)*` | LunarLearn/train/models/vision/efficientnet.py:278 |
| `EfficientNetB7` | class | `class EfficientNetB7(num_classes=1000, pretrained=False, **kwargs) *(bases: EfficientNet)*` | LunarLearn/train/models/vision/efficientnet.py:287 |
| `MobileNetV2` | class | `class MobileNetV2(num_classes=1000, width_mult=1.0, dropout_keep=0.2, norm_layer=BatchNorm2D, activation='relu6', final_activation=None, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/vision/mobilenet.py:77 |
| `MobileNetV2_0_5` | class | `class MobileNetV2_0_5(num_classes=1000, pretrained=False, **kwargs) *(bases: MobileNetV2)*` | LunarLearn/train/models/vision/mobilenet.py:179 |
| `MobileNetV2_1_0` | class | `class MobileNetV2_1_0(num_classes=1000, pretrained=False, **kwargs) *(bases: MobileNetV2)*` | LunarLearn/train/models/vision/mobilenet.py:187 |
| `RegNetY16GF` | class | `class RegNetY16GF(n_classes=1000, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/vision/regnet.py:73 |
| `ResNet` | class | `class ResNet(block, layers, num_classes, stem, groups=None, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/vision/resnet.py:6 |
| `ResNet18` | class | `class ResNet18(num_classes=1000, stem=True, pretrained=False) *(bases: ResNet)*` | LunarLearn/train/models/vision/resnet.py:57 |
| `ResNet34` | class | `class ResNet34(num_classes=1000, stem=True, pretrained=False) *(bases: ResNet)*` | LunarLearn/train/models/vision/resnet.py:62 |
| `ResNet50` | class | `class ResNet50(num_classes=1000, stem=True, pretrained=False) *(bases: ResNet)*` | LunarLearn/train/models/vision/resnet.py:67 |
| `ResNeXt50` | class | `class ResNeXt50(num_classes=1000, stem=True, groups=32, pretrained=False) *(bases: ResNet)*` | LunarLearn/train/models/vision/resnet.py:72 |
| `VGG` | class | `class VGG(arch='VGG16', num_classes=1000, use_norm=False, fc_hidden=4096, keep_prob=0.5, activation='relu', final_activation=None, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/vision/vgg.py:66 |
| `VGG11` | class | `class VGG11(num_classes=1000, pretrained=False, **kwargs) *(bases: VGG)*` | LunarLearn/train/models/vision/vgg.py:152 |
| `VGG13` | class | `class VGG13(num_classes=1000, pretrained=False, **kwargs) *(bases: VGG)*` | LunarLearn/train/models/vision/vgg.py:160 |
| `VGG16` | class | `class VGG16(num_classes=1000, pretrained=False, **kwargs) *(bases: VGG)*` | LunarLearn/train/models/vision/vgg.py:168 |
| `VGG19` | class | `class VGG19(num_classes=1000, pretrained=False, **kwargs) *(bases: VGG)*` | LunarLearn/train/models/vision/vgg.py:176 |
| `VIT_B16` | class | `class VIT_B16(img_size=224, n_classes=1000, keep_prob=1.0, pos_mode='learnable', norm=LayerNorm, norm_position='post', enc_share_weights=False, use_output_head=True, distillation=False, ff_activation='gelu', **kwargs) *(bases: Module)*` | LunarLearn/train/models/vision/vit_b16.py:8 |

#### `LunarLearn.train.models.nlp`
<sub>LunarLearn/train/models/nlp/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `GPT2` | class | `class GPT2(vocab_size: int=50257, d_model: int=768, n_heads: int=12, n_layers: int=12, max_len: int=1024, keep_prob: float=0.9, pretrained: bool=False) *(bases: Module)*` | LunarLearn/train/models/nlp/gpt2.py:7 |
| `GPT2Small` | class | `class GPT2Small(vocab_size, pretrained=False) *(bases: GPT2)*` | LunarLearn/train/models/nlp/gpt2.py:93 |
| `GPT2Medium` | class | `class GPT2Medium(vocab_size, pretrained=False) *(bases: GPT2)*` | LunarLearn/train/models/nlp/gpt2.py:102 |
| `GPT2Large` | class | `class GPT2Large(vocab_size, pretrained=False) *(bases: GPT2)*` | LunarLearn/train/models/nlp/gpt2.py:111 |
| `GPT2XL` | class | `class GPT2XL(vocab_size, pretrained=False) *(bases: GPT2)*` | LunarLearn/train/models/nlp/gpt2.py:120 |
| `BERT` | class | `class BERT(vocab_size: int=30522, d_model: int=768, n_heads: int=12, n_layers: int=12, max_len: int=512, keep_prob: float=0.9, use_mlm_head: bool=True, use_nsp_head: bool=True, pretrained: bool=False) *(bases: Module)*` | LunarLearn/train/models/nlp/bert.py:7 |
| `BERTTiny` | class | `class BERTTiny(vocab_size, pretrained: bool=False) *(bases: BERT)*` | LunarLearn/train/models/nlp/bert.py:76 |
| `BERTMini` | class | `class BERTMini(vocab_size, pretrained: bool=False) *(bases: BERT)*` | LunarLearn/train/models/nlp/bert.py:85 |
| `BERTSmall` | class | `class BERTSmall(vocab_size, pretrained: bool=False) *(bases: BERT)*` | LunarLearn/train/models/nlp/bert.py:94 |
| `BERTMedium` | class | `class BERTMedium(vocab_size, pretrained: bool=False) *(bases: BERT)*` | LunarLearn/train/models/nlp/bert.py:103 |
| `BERTLarge` | class | `class BERTLarge(vocab_size, pretrained: bool=False) *(bases: BERT)*` | LunarLearn/train/models/nlp/bert.py:112 |
| `LLaMA` | class | `class LLaMA(vocab_size: int=32000, d_model: int=4096, n_heads: int=32, n_kv_heads: int=32, n_layers: int=32, ff_dim: int=11008, max_len: int=2048, keep_prob: float=1.0, pretrained: bool=False) *(bases: Module)*` | LunarLearn/train/models/nlp/llama.py:10 |
| `LLaMA7B` | class | `class LLaMA7B(vocab_size=32000, pretrained: bool=False) *(bases: LLaMA)*` | LunarLearn/train/models/nlp/llama.py:89 |
| `LLaMA13B` | class | `class LLaMA13B(vocab_size=32000, pretrained: bool=False) *(bases: LLaMA)*` | LunarLearn/train/models/nlp/llama.py:101 |
| `LLaMA30B` | class | `class LLaMA30B(vocab_size=32000, pretrained: bool=False) *(bases: LLaMA)*` | LunarLearn/train/models/nlp/llama.py:113 |
| `LLaMA65B` | class | `class LLaMA65B(vocab_size=32000, pretrained: bool=False) *(bases: LLaMA)*` | LunarLearn/train/models/nlp/llama.py:125 |
| `T5` | class | `class T5(vocab_size: int=32128, d_model: int=768, n_heads: int=12, n_enc_layers: int=12, n_dec_layers: int=12, ff_dim: int=3072, max_len: int=512, keep_prob: float=0.9, pretrained: bool=False) *(bases: Module)*` | LunarLearn/train/models/nlp/t5.py:7 |
| `T5Small` | class | `class T5Small(vocab_size, pretrained=False) *(bases: T5)*` | LunarLearn/train/models/nlp/t5.py:69 |
| `T5Base` | class | `class T5Base(vocab_size, pretrained=False) *(bases: T5)*` | LunarLearn/train/models/nlp/t5.py:80 |
| `T5Large` | class | `class T5Large(vocab_size, pretrained=False) *(bases: T5)*` | LunarLearn/train/models/nlp/t5.py:91 |
| `T53B` | class | `class T53B(vocab_size, pretrained=False) *(bases: T5)*` | LunarLearn/train/models/nlp/t5.py:102 |
| `T511B` | class | `class T511B(vocab_size, pretrained=False) *(bases: T5)*` | LunarLearn/train/models/nlp/t5.py:113 |

#### `LunarLearn.train.models.segmentation`
<sub>LunarLearn/train/models/segmentation/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `DeepLabV3` | class | `class DeepLabV3(num_classes, filters=64, depth=4, atrous_rates=(6, 12, 18), norm_layer=BatchNorm2D, activation='relu', final_activation=None, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/segmentation/deeplab.py:69 |
| `DeepLabV3Plus` | class | `class DeepLabV3Plus(num_classes, filters=64, depth=4, atrous_rates=(6, 12, 18), norm_layer=BatchNorm2D, activation='relu', final_activation=None, low_level_filters=48, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/segmentation/deeplab.py:122 |
| `UNet` | class | `class UNet(num_classes, filters, depth, mode, norm_layer, activation, final_activation, pretrained=False) *(bases: Module)*` | LunarLearn/train/models/segmentation/unet.py:57 |

#### `LunarLearn.train.models.detection`
<sub>LunarLearn/train/models/detection/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `YOLOv3` | class | `class YOLOv3(num_classes, num_anchors_per_scale=3, small_first=True) *(bases: Module)*` | LunarLearn/train/models/detection/yolo.py:185 |

#### `LunarLearn.train.models.diffusion`
<sub>LunarLearn/train/models/diffusion/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `DDPM` | class | `class DDPM(eps_model: Module, schedule: DiffusionSchedule) *(bases: Module)*` | LunarLearn/train/models/diffusion/ddpm.py:162 |

#### `LunarLearn.train.models.hybrid`
<sub>LunarLearn/train/models/hybrid/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `CLIPImageEncoder` | class | `class CLIPImageEncoder(backbone: Module, emb_dim: int, normalize: bool=True) *(bases: Module)*` | LunarLearn/train/models/hybrid/clip.py:11 |
| `CLIPTextEncoder` | class | `class CLIPTextEncoder(backbone: Module, emb_dim: int, normalize: bool=True) *(bases: Module)*` | LunarLearn/train/models/hybrid/clip.py:31 |
| `CLIP` | class | `class CLIP(image_encoder: Module, text_encoder: Module, temp: float=0.07) *(bases: Module)*` | LunarLearn/train/models/hybrid/clip.py:51 |
| `CLIPLoss` | class | `class CLIPLoss() *(bases: BaseLoss)*` | LunarLearn/train/models/hybrid/clip.py:85 |
| `ConvLSTMClassifier` | class | `class ConvLSTMClassifier(hidden_channels_list: list[int], num_classes: int, kernel_size: int \| list \| tuple=3, padding: int \| str='same', keep_prob: float=0.8, return_sequences: bool=False, final_activation: str \| None=None) *(bases: Module)*` | LunarLearn/train/models/hybrid/convlstm_classifier.py:6 |

#### `LunarLearn.data`
<sub>LunarLearn/data/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `augmentation` | submodule | re-exported subpackage/module `LunarLearn.data.augmentation` | LunarLearn/data/__init__.py:1 |
| `dataloader` | submodule | re-exported subpackage/module `LunarLearn.data.dataloader` | LunarLearn/data/__init__.py:1 |
| `datasets` | submodule | re-exported subpackage/module `LunarLearn.data.datasets` | LunarLearn/data/__init__.py:1 |
| `synthetic` | submodule | re-exported subpackage/module `LunarLearn.data.synthetic` | LunarLearn/data/__init__.py:1 |

#### `LunarLearn.data.dataloader`
<sub>LunarLearn/data/dataloader/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `collate_xy_stack` | function | `def collate_xy_stack(batch)` | LunarLearn/data/dataloader/collate.py:76 |
| `collate_detection` | function | `def collate_detection(batch)` | LunarLearn/data/dataloader/collate.py:105 |
| `collate_segmentation` | function | `def collate_segmentation(batch, image_key='image', mask_key='mask')` | LunarLearn/data/dataloader/collate.py:139 |
| `collate_pad_tokens` | function | `def collate_pad_tokens(batch, pad_id=0, label_key='label', ids_key='input_ids')` | LunarLearn/data/dataloader/collate.py:173 |
| `collate_clip` | function | `def collate_clip(batch, image_key='image')` | LunarLearn/data/dataloader/collate.py:247 |
| `collate_pad_fields` | function | `def collate_pad_fields(batch, pad_id=0, keys=('input_ids',), return_mask=True)` | LunarLearn/data/dataloader/collate.py:277 |
| `collate_lm_next_token` | function | `def collate_lm_next_token(batch, ids_key='input_ids', labels_key='labels')` | LunarLearn/data/dataloader/collate.py:351 |
| `collate_seq2seq_pad` | function | `def collate_seq2seq_pad(batch, pad_id=0, src_key='src', tgt_key='tgt')` | LunarLearn/data/dataloader/collate.py:388 |
| `collate_tracking` | function | `def collate_tracking(batch)` | LunarLearn/data/dataloader/collate.py:519 |
| `collate_video` | function | `def collate_video(batch, key='video')` | LunarLearn/data/dataloader/collate.py:468 |
| `DataLoader` | class | `class DataLoader(dataset, batch_size=32, shuffle=True, to_tensor=True, collate_fn=None, normalize=False, stats_from=None, mean=None, std=None, channel_dim=1, eps=1e-08, normalize_key=None)` | LunarLearn/data/dataloader/dataloader.py:10 |
| `DatasetBundle` | class | `class DatasetBundle` | LunarLearn/data/dataloader/datasets.py:23 |
| `Dataset` | class | `class Dataset(to_tensor=False)` | LunarLearn/data/dataloader/datasets.py:31 |
| `IterableDataset` | class | `class IterableDataset(to_tensor=False)` | LunarLearn/data/dataloader/datasets.py:46 |
| `ArrayDataset` | class | `class ArrayDataset(X, Y, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:58 |
| `GeneratorDataset` | class | `class GeneratorDataset(generator_fn, length=None, to_tensor=False) *(bases: IterableDataset)*` | LunarLearn/data/dataloader/datasets.py:79 |
| `DictDataset` | class | `class DictDataset(data, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:104 |
| `SequenceDataset` | class | `class SequenceDataset(sequences, labels=None, max_len=None, pad_id=0, truncate=True, one_hot=False, num_classes=None, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:144 |
| `PackedSequenceDataset` | class | `class PackedSequenceDataset(sequences, block_size, stride=None, sep_id=None, next_token=True, drop_last=True, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:219 |
| `ImageDataset` | class | `class ImageDataset(path, size=(64, 64), to_tensor=False, one_hot=False, transform=None, target_transform=None, return_path=False, label_dtype=np.int64, x_dtype=None) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:300 |
| `CSVImageDataset` | class | `class CSVImageDataset(csv_file, img_root='', size=(64, 64), to_tensor=False, one_hot=False, delimiter=',', num_classes=None, transform=None, target_transform=None, return_path=False, label_dtype=np.int64, x_dtype=None) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:380 |
| `TextFolderDataset` | class | `class TextFolderDataset(root, tokenizer=None, max_len=None, pad_id=0, truncate=True, one_hot=True, encoding='utf-8', extensions=('.txt',), to_tensor=False, dtype=None) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:461 |
| `CSVTextDataset` | class | `class CSVTextDataset(csv_file, text_col='text', label_col='label', delimiter=',', text_root='', tokenizer=None, max_len=None, pad_id=0, truncate=True, one_hot=False, num_classes=None, encoding='utf-8', to_tensor=False, dtype=None) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:539 |
| `JSONLTextDataset` | class | `class JSONLTextDataset(jsonl_file, text_key='text', label_key='label', tokenizer=None, max_len=None, pad_id=0, truncate=True, one_hot=False, num_classes=None, encoding='utf-8', to_tensor=False, dtype=None) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:636 |
| `TextFileDataset` | class | `class TextFileDataset(path, tokenizer=None, encoding='utf-8', line_mode=True, strip_lines=True, block_size=None, stride=None, drop_last=True, next_token=False, pad_id=0, max_len=None, truncate=True, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:730 |
| `TextLabelDataset` | class | `class TextLabelDataset(texts, labels, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:855 |
| `AugmentedDataset` | class | `class AugmentedDataset(dataset, transform=None, to_tensor=None) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:872 |
| `AugmentedIterableDataset` | class | `class AugmentedIterableDataset(dataset, transform=None, to_tensor=None) *(bases: IterableDataset)*` | LunarLearn/data/dataloader/datasets.py:900 |
| `LazyDataset` | class | `class LazyDataset(loader_fn, length, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:923 |
| `ConcatDataset` | class | `class ConcatDataset(datasets, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:949 |
| `PairedDataset` | class | `class PairedDataset(X, Y, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:977 |
| `MixedDataset` | class | `class MixedDataset(datasets, sampling_probs=None, to_tensor=False) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:1005 |
| `SubsetDataset` | class | `class SubsetDataset(dataset, indices, to_tensor=None) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:1045 |
| `CacheDataset` | class | `class CacheDataset(dataset, max_size=10000, copy=False, to_tensor=None) *(bases: Dataset)*` | LunarLearn/data/dataloader/datasets.py:1067 |
| `train_test_split_indices` | function | `def train_test_split_indices(n_samples: int, test_size: float \| int \| None=None, shuffle: bool=True, stratify: Optional[Tensor \| xp.ndarray \| Iterable]=None, random_state: Optional[int]=None) -> Tuple[xp.ndarray, xp.ndarray]` | LunarLearn/data/dataloader/split.py:40 |
| `KFold` | class | `class KFold(n_splits: int=5, shuffle: bool=False, random_state: Optional[int]=None)` | LunarLearn/data/dataloader/split.py:127 |
| `StratifiedKFold` | class | `class StratifiedKFold(n_splits: int=5, shuffle: bool=False, random_state: Optional[int]=None)` | LunarLearn/data/dataloader/split.py:176 |
| `ShuffleSplit` | class | `class ShuffleSplit(n_splits: int=5, test_size: float \| int \| None=None, train_size: float \| int \| None=None, random_state: Optional[int]=None)` | LunarLearn/data/dataloader/split.py:260 |
| `StratifiedShuffleSplit` | class | `class StratifiedShuffleSplit(n_splits: int=5, test_size: float \| int \| None=None, random_state: Optional[int]=None)` | LunarLearn/data/dataloader/split.py:322 |
| `split_dataset_by_indices` | function | `def split_dataset_by_indices(dataset, train_idx, test_idx)` | LunarLearn/data/dataloader/utils.py:113 |
| `random_split` | function | `def random_split(dataset, lengths, random_state=None)` | LunarLearn/data/dataloader/utils.py:117 |

#### `LunarLearn.data.datasets`
<sub>LunarLearn/data/datasets/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `load_iris` | function | `def load_iris(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None)` | LunarLearn/data/datasets/datasets.py:29 |
| `load_wine` | function | `def load_wine(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None)` | LunarLearn/data/datasets/datasets.py:69 |
| `load_breast_cancer_wisconsin` | function | `def load_breast_cancer_wisconsin(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, drop_id=True)` | LunarLearn/data/datasets/datasets.py:101 |
| `load_digits` | function | `def load_digits(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, split='all')` | LunarLearn/data/datasets/datasets.py:136 |
| `load_titanic` | function | `def load_titanic(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, encode='onehot')` | LunarLearn/data/datasets/datasets.py:189 |
| `load_adult` | function | `def load_adult(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, split='train', one_hot=True, drop_missing=True)` | LunarLearn/data/datasets/datasets.py:282 |
| `load_california_housing` | function | `def load_california_housing(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None)` | LunarLearn/data/datasets/datasets.py:411 |
| `load_diabetes` | function | `def load_diabetes(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, scaled=True)` | LunarLearn/data/datasets/datasets.py:470 |
| `load_ames_housing` | function | `def load_ames_housing(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, one_hot=True, drop_missing=False, target_col=None)` | LunarLearn/data/datasets/datasets.py:522 |
| `load_20newsgroups` | function | `def load_20newsgroups(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, subset='train', tokenizer=None)` | LunarLearn/data/datasets/datasets.py:712 |
| `load_sms_spam` | function | `def load_sms_spam(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None)` | LunarLearn/data/datasets/datasets.py:767 |
| `load_imdb_reviews` | function | `def load_imdb_reviews(*, subset='train', return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None)` | LunarLearn/data/datasets/datasets.py:841 |
| `load_mnist` | function | `def load_mnist(*, subset='train', return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, normalize=True)` | LunarLearn/data/datasets/datasets.py:913 |
| `load_fashion_mnist` | function | `def load_fashion_mnist(*, subset='train', return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, normalize=True)` | LunarLearn/data/datasets/datasets.py:988 |
| `load_olivetti_faces` | function | `def load_olivetti_faces(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, flatten=False, normalize=True)` | LunarLearn/data/datasets/datasets.py:1055 |
| `load_movielens` | function | `def load_movielens(*, version='100k', return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None)` | LunarLearn/data/datasets/datasets.py:1124 |
| `load_goodbooks_10k` | function | `def load_goodbooks_10k(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, max_rows=None)` | LunarLearn/data/datasets/datasets.py:1203 |
| `load_cifar10` | function | `def load_cifar10(*, subset='train', return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, normalize=True)` | LunarLearn/data/datasets/datasets.py:1260 |
| `load_cifar100` | function | `def load_cifar100(*, subset='train', label_mode='fine', return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, normalize=True)` | LunarLearn/data/datasets/datasets.py:1336 |
| `load_svhn` | function | `def load_svhn(*, subset='train', include_extra=False, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, normalize=True)` | LunarLearn/data/datasets/datasets.py:1414 |
| `load_stl10` | function | `def load_stl10(*, subset='train', include_unlabeled=False, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, normalize=True)` | LunarLearn/data/datasets/datasets.py:1499 |
| `load_ag_news` | function | `def load_ag_news(*, subset='train', return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, download=True)` | LunarLearn/data/datasets/datasets.py:1608 |
| `load_tiny_shakespeare` | function | `def load_tiny_shakespeare(*, return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, download=True, block_size=128, stride=128, tokenizer=None, return_text=False)` | LunarLearn/data/datasets/datasets.py:1682 |
| `load_oxford_iiit_pet` | function | `def load_oxford_iiit_pet(*, subset='trainval', return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, task='classification', include_binary=False, download=True)` | LunarLearn/data/datasets/datasets.py:1855 |
| `load_voc2007_detection` | function | `def load_voc2007_detection(*, subset='trainval', return_X_y=True, as_dataset=False, dtype=None, shuffle=False, random_state=None, data_home=None, download=True)` | LunarLearn/data/datasets/datasets.py:2022 |

#### `LunarLearn.data.augmentation`
<sub>LunarLearn/data/augmentation/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `Compose` | class | `class Compose(transforms)` | LunarLearn/data/augmentation/base.py:6 |
| `RandomApply` | class | `class RandomApply(transform, p=0.5)` | LunarLearn/data/augmentation/base.py:16 |
| `RandomChoice` | class | `class RandomChoice(transforms)` | LunarLearn/data/augmentation/base.py:27 |
| `ApplyToKey` | class | `class ApplyToKey(key, transform)` | LunarLearn/data/augmentation/base.py:55 |
| `RandomCropPadResize` | class | `class RandomCropPadResize(out_size, pad=4, p=1.0, mode='bilinear')` | LunarLearn/data/augmentation/image.py:25 |
| `RandomHorizontalFlip` | class | `class RandomHorizontalFlip(p=0.5)` | LunarLearn/data/augmentation/image.py:47 |
| `RandomVerticalFlip` | class | `class RandomVerticalFlip(p=0.5)` | LunarLearn/data/augmentation/image.py:57 |
| `RandomRotation` | class | `class RandomRotation(degrees=10.0, mode='bilinear', padding='zeros')` | LunarLearn/data/augmentation/image.py:67 |
| `RandomTranslate` | class | `class RandomTranslate(max_shift=4, mode='bilinear', padding='zeros')` | LunarLearn/data/augmentation/image.py:91 |
| `RandomShear` | class | `class RandomShear(shear_deg=10.0, mode='bilinear', padding='zeros')` | LunarLearn/data/augmentation/image.py:106 |
| `RandomAffine` | class | `class RandomAffine(degrees=10.0, translate=0.1, scale=(0.9, 1.1), shear_deg=10.0, mode='bilinear', padding='zeros')` | LunarLearn/data/augmentation/image.py:136 |
| `RandomZoom` | class | `class RandomZoom(scale=(0.8, 1.2), mode='bilinear', padding='zeros')` | LunarLearn/data/augmentation/image.py:183 |
| `RandomPerspective` | class | `class RandomPerspective(distortion=0.2, p=0.5, mode='bilinear', padding='zeros')` | LunarLearn/data/augmentation/image.py:202 |
| `CenterCrop` | class | `class CenterCrop(size)` | LunarLearn/data/augmentation/image.py:229 |
| `FiveCrop` | class | `class FiveCrop(size)` | LunarLearn/data/augmentation/image.py:237 |
| `TenCrop` | class | `class TenCrop(size)` | LunarLearn/data/augmentation/image.py:257 |
| `ColorJitter` | class | `class ColorJitter(brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0, p=1.0)` | LunarLearn/data/augmentation/image.py:274 |
| `GammaCorrection` | class | `class GammaCorrection(gamma=(0.8, 1.2), p=0.5)` | LunarLearn/data/augmentation/image.py:331 |
| `RandomGrayscale` | class | `class RandomGrayscale(p=0.2)` | LunarLearn/data/augmentation/image.py:344 |
| `Invert` | class | `class Invert(p=0.2)` | LunarLearn/data/augmentation/image.py:356 |
| `Solarize` | class | `class Solarize(threshold=0.5, p=0.2)` | LunarLearn/data/augmentation/image.py:367 |
| `Posterize` | class | `class Posterize(bits=4, p=0.2)` | LunarLearn/data/augmentation/image.py:379 |
| `HistogramEqualize` | class | `class HistogramEqualize(bins=256, p=0.2)` | LunarLearn/data/augmentation/image.py:392 |
| `GaussianNoise` | class | `class GaussianNoise(std=0.05, p=0.5)` | LunarLearn/data/augmentation/image.py:424 |
| `SaltPepperNoise` | class | `class SaltPepperNoise(amount=0.02, salt_vs_pepper=0.5, p=0.5)` | LunarLearn/data/augmentation/image.py:437 |
| `GaussianBlur` | class | `class GaussianBlur(sigma=(0.5, 1.5), p=0.3)` | LunarLearn/data/augmentation/image.py:455 |
| `MotionBlur` | class | `class MotionBlur(ksize=7, p=0.2)` | LunarLearn/data/augmentation/image.py:472 |
| `FakeJPEGArtifacts` | class | `class FakeJPEGArtifacts(block=8, q=(8, 32), p=0.2)` | LunarLearn/data/augmentation/image.py:491 |
| `RandomErasing` | class | `class RandomErasing(p=0.25, area=(0.02, 0.2), aspect=(0.3, 3.3), value='random')` | LunarLearn/data/augmentation/image.py:522 |
| `Cutout` | class | `class Cutout *(bases: RandomErasing)*` | LunarLearn/data/augmentation/image.py:551 |
| `GridMask` | class | `class GridMask(p=0.2, d=(16, 32), ratio=0.5)` | LunarLearn/data/augmentation/image.py:555 |
| `ElasticTransform` | class | `class ElasticTransform(alpha=8.0, sigma=3.0, p=0.2, mode='bilinear', padding='border')` | LunarLearn/data/augmentation/image.py:659 |
| `RandomDistortion` | class | `class RandomDistortion(p=0.2)` | LunarLearn/data/augmentation/image.py:699 |
| `Normalize` | class | `class Normalize(mean, std, eps=1e-06)` | LunarLearn/data/augmentation/image.py:714 |
| `RandomChannelDropout` | class | `class RandomChannelDropout(p=0.05, drop_value=0.0)` | LunarLearn/data/augmentation/image.py:725 |
| `mixup_batch` | function | `def mixup_batch(X, Y, alpha=0.2)` | LunarLearn/data/augmentation/image.py:581 |
| `cutmix_batch` | function | `def cutmix_batch(X, Y, alpha=1.0)` | LunarLearn/data/augmentation/image.py:610 |
| `GaussianJitter` | class | `class GaussianJitter(sigma=0.05, feature_std=None, p=0.5, eps=1e-08, dtype=None)` | LunarLearn/data/augmentation/tabular.py:19 |
| `FeatureScalingJitter` | class | `class FeatureScalingJitter(sigma=0.03, p=0.5, dtype=None)` | LunarLearn/data/augmentation/tabular.py:48 |
| `QuantizationNoise` | class | `class QuantizationNoise(step=None, q=0.02, feature_std=None, p=0.3, dtype=None, eps=1e-08)` | LunarLearn/data/augmentation/tabular.py:67 |
| `FeatureDropout` | class | `class FeatureDropout(p_feat=0.05, missing_value=0.0, p=0.5, dtype=None)` | LunarLearn/data/augmentation/tabular.py:105 |
| `RandomImputationNoise` | class | `class RandomImputationNoise(impute_values, noise_sigma=0.02, missing_value=0.0, p=0.5, dtype=None)` | LunarLearn/data/augmentation/tabular.py:130 |
| `bootstrap_resample` | function | `def bootstrap_resample(X, y=None, n_samples=None)` | LunarLearn/data/augmentation/tabular.py:165 |
| `smote_resample` | function | `def smote_resample(X, y, minority_class=None, k=5, n_samples=None)` | LunarLearn/data/augmentation/tabular.py:182 |
| `borderline_smote_resample` | function | `def borderline_smote_resample(X, y, minority_class=None, k=5, m=10, n_samples=None)` | LunarLearn/data/augmentation/tabular.py:226 |
| `adasyn_resample` | function | `def adasyn_resample(X, y, minority_class=None, m=10, n_samples=None)` | LunarLearn/data/augmentation/tabular.py:285 |
| `tabular_mixup_batch` | function | `def tabular_mixup_batch(X, y, alpha=0.2)` | LunarLearn/data/augmentation/tabular.py:361 |
| `CategorySwapWithinClass` | class | `class CategorySwapWithinClass(X_ref, y_ref, cat_idx, p_row=0.3, p_cat=0.5)` | LunarLearn/data/augmentation/tabular.py:393 |
| `rare_category_sample_weights` | function | `def rare_category_sample_weights(X, cat_idx, power=1.0, eps=1e-06)` | LunarLearn/data/augmentation/tabular.py:445 |
| `rare_category_resample` | function | `def rare_category_resample(X, y=None, cat_idx=None, n_samples=None, power=1.0)` | LunarLearn/data/augmentation/tabular.py:473 |
| `SynonymReplacement` | class | `class SynonymReplacement(n=1, synonyms='small', tokenizer=simple_word_tokenize, detokenizer=simple_word_detokenize)` | LunarLearn/data/augmentation/text.py:21 |
| `RandomDeletion` | class | `class RandomDeletion(p=0.1, tokenizer=simple_word_tokenize, detokenizer=simple_word_detokenize)` | LunarLearn/data/augmentation/text.py:64 |
| `RandomSwap` | class | `class RandomSwap(n=1, tokenizer=simple_word_tokenize, detokenizer=simple_word_detokenize)` | LunarLearn/data/augmentation/text.py:90 |
| `RandomInsertion` | class | `class RandomInsertion(n=1, synonyms='small', tokenizer=simple_word_tokenize, detokenizer=simple_word_detokenize)` | LunarLearn/data/augmentation/text.py:114 |
| `CharTypos` | class | `class CharTypos(p_char=0.02)` | LunarLearn/data/augmentation/text.py:147 |
| `RandomCharDeleteInsert` | class | `class RandomCharDeleteInsert(p_delete=0.01, p_insert=0.01, alphabet=None)` | LunarLearn/data/augmentation/text.py:164 |
| `RandomCasing` | class | `class RandomCasing(p=0.03)` | LunarLearn/data/augmentation/text.py:184 |
| `PunctWhitespaceNoise` | class | `class PunctWhitespaceNoise(p_space=0.05, p_punct=0.03)` | LunarLearn/data/augmentation/text.py:198 |
| `BackTranslation` | class | `class BackTranslation(translate_fn=None, strict=False)` | LunarLearn/data/augmentation/text.py:228 |
| `Paraphrase` | class | `class Paraphrase(paraphrase_fn=None, strict=False)` | LunarLearn/data/augmentation/text.py:244 |
| `WordDropout` | class | `class WordDropout(p=0.1, tokenizer=simple_word_tokenize, detokenizer=simple_word_detokenize)` | LunarLearn/data/augmentation/text.py:264 |
| `TokenDropoutIds` | class | `class TokenDropoutIds(p=0.1, mask_id=0, keep_ids=None)` | LunarLearn/data/augmentation/text.py:287 |
| `SpanMaskingIds` | class | `class SpanMaskingIds(p=0.15, span_len=(2, 5), mask_id=0, keep_ids=None)` | LunarLearn/data/augmentation/text.py:315 |
| `TextAugmentViaTokenizer` | class | `class TextAugmentViaTokenizer(tokenizer, text_transform, encode_kwargs=None, decode_kwargs=None)` | LunarLearn/data/augmentation/text.py:373 |
| `Jitter` | class | `class Jitter(std=0.01, p=0.5, dtype=None)` | LunarLearn/data/augmentation/time.py:18 |
| `Scaling` | class | `class Scaling(sigma=0.05, per_channel=False, p=0.5, dtype=None)` | LunarLearn/data/augmentation/time.py:44 |
| `TimeShift` | class | `class TimeShift(max_shift=10, p=0.5)` | LunarLearn/data/augmentation/time.py:68 |
| `WindowSlicing` | class | `class WindowSlicing(min_frac=0.7, p=0.5, mode='linear', dtype=None)` | LunarLearn/data/augmentation/time.py:88 |
| `Permutation` | class | `class Permutation(n_segments=4, p=0.5)` | LunarLearn/data/augmentation/time.py:119 |
| `TimeMask` | class | `class TimeMask(max_frac=0.2, value=0.0, p=0.5, dtype=None)` | LunarLearn/data/augmentation/time.py:146 |
| `TimeWarp` | class | `class TimeWarp(sigma=0.2, smooth=9, p=0.3, mode='linear', dtype=None)` | LunarLearn/data/augmentation/time.py:170 |
| `MagnitudeWarp` | class | `class MagnitudeWarp(sigma=0.2, smooth=9, per_channel=False, p=0.3, dtype=None)` | LunarLearn/data/augmentation/time.py:206 |
| `FrequencyDropout` | class | `class FrequencyDropout(drop_frac=0.1, p=0.2)` | LunarLearn/data/augmentation/time.py:242 |
| `timeseries_mixup_batch` | function | `def timeseries_mixup_batch(X, y, alpha=0.2)` | LunarLearn/data/augmentation/time.py:277 |

#### `LunarLearn.data.synthetic`
<sub>LunarLearn/data/synthetic/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `make_addition_next_token` | function | `def make_addition_next_token(n_samples=2000, max_digits=3, pad_token=0, bos_token=1, eos_token=2, plus_token=13, eq_token=14, random_state=None)` | LunarLearn/data/synthetic/make_addition_next_token.py:10 |
| `make_addition_seq2seq` | function | `def make_addition_seq2seq(n_samples=2000, max_digits=3, pad_token=0, bos_token=1, eos_token=2, plus_token=13, eq_token=14, random_state=None)` | LunarLearn/data/synthetic/make_addition_seq2seq.py:9 |
| `make_attribute_binding` | function | `def make_attribute_binding(n_samples=2000, image_size=64, channels=3, shapes=('square', 'circle'), colors=('red', 'blue'), include_positions=False, rotation=True, noise_std=0.02, background=0.0, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_attribute_binding.py:14 |
| `make_bars_stripes` | function | `def make_bars_stripes(n_samples=5000, image_size=32, channels=1, orientations=('h', 'v', 'd'), freq_range=(2, 10), thickness_range=(0.25, 0.75), phase_jitter=True, invert_prob=0.5, contrast_range=(0.7, 1.0), bg_range=(0.0, 0.2), noise_std=0.05, blur_strength=0.0, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_bars_stripes.py:8 |
| `make_bouncing_shapes_tracking` | function | `def make_bouncing_shapes_tracking(n_sequences=200, seq_len=30, frame_size=64, channels=1, n_objects=5, shapes=('circle', 'square'), radius_range=(5, 10), speed_range=(1.0, 3.0), background=0.0, noise_std=0.0, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_bouncing_shapes_tracking.py:16 |
| `make_bouncing_shapes` | function | `def make_bouncing_shapes(n_sequences=500, seq_len=20, frame_size=64, channels=1, n_objects_range=(2, 5), shapes=('circle', 'square', 'triangle'), radius_range=(5, 10), speed_range=(1.0, 3.0), background=0.0, noise_std=0.0, merge_prob=0.0, merge_growth=1.15, return_events=True, return_next_frame_pairs=False, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_bouncing_shapes.py:16 |
| `make_checkerboard` | function | `def make_checkerboard(n_samples=5000, n_squares=4, low=0.0, high=1.0, feature_noise=0.0, flip_y=0.0, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_checkerboard.py:8 |
| `make_classification` | function | `def make_classification(n_samples=100, n_features=20, n_informative=2, n_redundant=2, n_repeated=0, class_weights=None, n_classes=2, n_clusters_per_class=2, class_sep=1.0, flip_y=0.01, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_classification.py:8 |
| `make_copy_task` | function | `def make_copy_task(n_samples=2000, vocab_size=50, min_len=4, max_len=20, pad_token=0, bos_token=1, eos_token=2, random_state=None)` | LunarLearn/data/synthetic/make_copy_task.py:10 |
| `make_dyck_next_token` | function | `def make_dyck_next_token(n_samples=2000, max_len=64, max_depth=8, pad_token=0, bos_token=1, eos_token=2, open_token=3, close_token=4, random_state=None)` | LunarLearn/data/synthetic/make_dyck_next_token.py:10 |
| `make_gaussian_blobs_segmentation` | function | `def make_gaussian_blobs_segmentation(n_samples=200, image_size=128, n_blobs=6, sigma_range=(6.0, 20.0), channels=1, noise_std=0.02, return_image=True, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_gaussian_blobs_segmentation.py:9 |
| `make_gaussian_quantiles` | function | `def make_gaussian_quantiles(n_samples=2000, n_features=2, n_classes=3, noise=0.0, elliptical=False, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_gaussian_quantiles.py:8 |
| `make_imbalanced_classification` | function | `def make_imbalanced_classification(n_samples=1000, n_features=20, n_classes=2, imbalance_ratio=0.1, class_weights=None, **kwargs)` | LunarLearn/data/synthetic/make_imbalanced_classification.py:4 |
| `make_low_rank_subspace` | function | `def make_low_rank_subspace(n_samples=2000, n_features=50, rank=5, noise=0.1, center=True, orthonormal=True, shuffle=True, random_state=None, dtype=None, return_components=False)` | LunarLearn/data/synthetic/make_low_rank_subspace.py:8 |
| `make_moving_mnist` | function | `def make_moving_mnist(digits, n_sequences=1000, seq_len=20, frame_size=64, n_digits=2, velocity_range=(1, 3), bounce=True, compose='max', noise_std=0.0, shuffle=True, random_state=None, dtype=None, return_next_frame_pairs=False)` | LunarLearn/data/synthetic/make_moving_mnist.py:9 |
| `make_outliers` | function | `def make_outliers(n_samples=2000, n_features=2, outlier_ratio=0.05, inlier_std=1.0, outlier_mode='uniform', box_scale=8.0, far_center_scale=8.0, outlier_std=0.5, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_outliers.py:8 |
| `make_procedural_textures` | function | `def make_procedural_textures(n_samples=2000, image_size=64, channels=1, modes=('blobs', 'checkerboard', 'stripes', 'gradient'), mode_weights=None, mix_prob=0.25, noise_std=0.02, contrast_jitter=(0.8, 1.2), brightness_jitter=(-0.1, 0.1), shuffle=True, random_state=None, dtype=None, return_labels=False)` | LunarLearn/data/synthetic/make_procedural_textures.py:14 |
| `make_regression` | function | `def make_regression(n_samples=100, n_features=20, n_informative=10, n_targets=1, bias=0.0, noise=0.0, correlation=0.0, heteroscedastic=0.0, shuffle=True, coef=False, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_regression.py:8 |
| `make_reverse_task` | function | `def make_reverse_task(n_samples=2000, vocab_size=50, min_len=4, max_len=20, pad_token=0, bos_token=1, eos_token=2, random_state=None)` | LunarLearn/data/synthetic/make_reverse_task.py:10 |
| `make_shapes_caption` | function | `def make_shapes_caption(n_samples=2000, image_size=64, channels=3, n_objects_range=(1, 2), shape_scale=(0.18, 0.32), rotation=True, background='lowfreq', bg_strength=(0.0, 0.25), noise_std=0.02, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_shapes_caption.py:15 |
| `make_shapes_detection_occluded` | function | `def make_shapes_detection_occluded(n_samples=500, image_size=64, channels=1, min_objects=3, max_objects=8, shape_scale=(0.14, 0.3), rotation=True, crowd_radius=0.18, min_iou=0.15, max_iou=0.85, max_tries=200, background='lowfreq', bg_strength=(0.0, 0.3), noise_std=0.03, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_shapes_detection_occluded.py:18 |
| `make_shapes_detection` | function | `def make_shapes_detection(n_samples=500, image_size=64, channels=1, min_objects=1, max_objects=5, shape_scale=(0.12, 0.3), rotation=True, background='lowfreq', bg_strength=(0.0, 0.35), noise_std=0.03, max_tries=50, min_iou_avoid=0.0, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_shapes_detection.py:18 |
| `make_shapes_segmentation` | function | `def make_shapes_segmentation(n_samples=1000, image_size=64, channels=1, min_objects=1, max_objects=5, shape_scale=(0.12, 0.32), rotation=True, background='lowfreq', bg_strength=(0.0, 0.3), noise_std=0.03, overlap=True, max_tries=100, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_shapes_segmentation.py:18 |
| `make_shapes_shortcut` | function | `def make_shapes_shortcut(n_samples=4000, image_size=32, channels=1, shape_scale=(0.25, 0.55), rotation=True, translate=0.25, background='lowfreq', bg_strength=(0.0, 0.35), clutter=2, clutter_scale=(0.08, 0.2), noise_std=0.05, p_shortcut=0.9, watermark_size=6, watermark_intensity=(0.6, 1.0), watermark_corners=('tl', 'tr', 'bl'), flip_y=0.0, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_shapes_shortcut.py:9 |
| `make_shapes` | function | `def make_shapes(n_samples=2000, image_size=32, channels=1, n_classes=3, shape_scale=(0.25, 0.55), rotation=True, translate=0.25, background='lowfreq', bg_strength=(0.0, 0.35), clutter=2, clutter_scale=(0.08, 0.2), noise_std=0.05, flip_y=0.0, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_shapes.py:9 |
| `make_sort_task` | function | `def make_sort_task(n_samples=2000, vocab_size=50, min_len=4, max_len=20, pad_token=0, bos_token=1, eos_token=2, random_state=None, key_mod=None)` | LunarLearn/data/synthetic/make_sort_task.py:10 |
| `make_sparse_classification` | function | `def make_sparse_classification(n_samples=3000, n_features=20000, n_informative=50, n_classes=2, density=0.001, class_weights=None, flip_y=0.0, distribution='lognormal', nonnegative=True, boost=4.0, tfidf_like=True, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_sparse_classification.py:8 |
| `make_sparse_regression` | function | `def make_sparse_regression(n_samples=2000, n_features=30000, n_informative=100, density=0.001, noise=0.0, bias=0.0, distribution='lognormal', nonnegative=False, tfidf_like=False, coef=False, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_sparse_regression.py:8 |
| `make_spirals` | function | `def make_spirals(n_samples=2000, n_classes=2, turns=3.0, noise=0.2, radius_scale=1.0, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_spirals.py:9 |
| `make_synthetic_qa` | function | `def make_synthetic_qa(n_samples=2000, n_people_range=(2, 4), max_count=9, entities=('apples', 'bananas', 'coins'), names=('Alice', 'Bob', 'Charlie', 'Diana', 'Eve', 'Frank', 'Grace', 'Heidi'), tasks=('who_more', 'who_less', 'difference', 'total', 'compare_yesno'), shuffle=True, random_state=None)` | LunarLearn/data/synthetic/make_synthetic_qa.py:4 |
| `make_synthetic_ratings` | function | `def make_synthetic_ratings(n_users=1000, n_items=1500, rank=20, sparsity=0.98, noise_std=0.1, biased=True, rating_scale=(1.0, 5.0), implicit=False, missingness='uniform', pop_alpha=1.0, act_alpha=0.5, propensity_clip=0.95, seed_timestamp=False, random_state=None, dtype=None, return_factors=False)` | LunarLearn/data/synthetic/make_synthetic_ratings.py:8 |
| `make_varying_density_blobs` | function | `def make_varying_density_blobs(n_samples=2000, centers=None, cluster_stds=(0.2, 0.8, 1.6), weights=None, noise_ratio=0.0, noise_box=None, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_varying_density_blobs.py:8 |
| `make_voronoi_segmentation` | function | `def make_voronoi_segmentation(n_samples=200, image_size=128, n_regions=8, channels=1, background='none', noise_std=0.02, return_image=True, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_voronoi_segmentation.py:10 |
| `make_xor` | function | `def make_xor(n_samples=1000, low=-1.0, high=1.0, feature_noise=0.0, flip_y=0.0, shuffle=True, random_state=None, dtype=None)` | LunarLearn/data/synthetic/make_xor.py:8 |

#### `LunarLearn.ml`
<sub>LunarLearn/ml/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `cluster` | submodule | re-exported subpackage/module `LunarLearn.ml.cluster` | LunarLearn/ml/__init__.py:1 |
| `decomp` | submodule | re-exported subpackage/module `LunarLearn.ml.decomp` | LunarLearn/ml/__init__.py:2 |
| `ensemble` | submodule | re-exported subpackage/module `LunarLearn.ml.ensemble` | LunarLearn/ml/__init__.py:3 |
| `linear` | submodule | re-exported subpackage/module `LunarLearn.ml.linear` | LunarLearn/ml/__init__.py:4 |
| `naive_bayes` | submodule | re-exported subpackage/module `LunarLearn.ml.naive_bayes` | LunarLearn/ml/__init__.py:5 |
| `neighbors` | submodule | re-exported subpackage/module `LunarLearn.ml.neighbors` | LunarLearn/ml/__init__.py:6 |
| `preprocessing` | submodule | re-exported subpackage/module `LunarLearn.ml.preprocessing` | LunarLearn/ml/__init__.py:7 |
| `recommender` | submodule | re-exported subpackage/module `LunarLearn.ml.recommender` | LunarLearn/ml/__init__.py:8 |
| `svm` | submodule | re-exported subpackage/module `LunarLearn.ml.svm` | LunarLearn/ml/__init__.py:9 |
| `tree` | submodule | re-exported subpackage/module `LunarLearn.ml.tree` | LunarLearn/ml/__init__.py:10 |

#### `LunarLearn.ml.linear`
<sub>LunarLearn/ml/linear/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `ElasticNetRegression` | class | `class ElasticNetRegression(alpha: float=1.0, l1_ratio: float=0.5, fit_intercept: bool=True, max_iter: int=1000, tol: float=0.0001) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/linear/elsaticnet_regression.py:9 |
| `LassoRegression` | class | `class LassoRegression(alpha: float=1.0, fit_intercept: bool=True, max_iter: int=1000, tol: float=0.0001) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/linear/lasso_regression.py:10 |
| `LinearRegression` | class | `class LinearRegression(fit_intercept: bool=True) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/linear/linear_regression.py:10 |
| `LogisticRegression` | class | `class LogisticRegression(lr: float=0.1, optim: BaseOptimizer=SGD, max_iter: int=1000, C: float=1.0, fit_intercept: bool=True) *(bases: Estimator, ClassifierMixin)*` | LunarLearn/ml/linear/logistic_regression.py:12 |
| `RidgeRegression` | class | `class RidgeRegression(alpha: float=1.0, fit_intercept: bool=True) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/linear/ridge_regression.py:10 |

#### `LunarLearn.ml.tree`
<sub>LunarLearn/ml/tree/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `DecisionTreeClassifier` | class | `class DecisionTreeClassifier(max_depth: int \| None=None, min_samples_split: int=2, min_samples_leaf: int=1) *(bases: Estimator, ClassifierMixin)*` | LunarLearn/ml/tree/decision_tree_classifier.py:11 |
| `DecisionTreeRegressor` | class | `class DecisionTreeRegressor(max_depth: int \| None=None, min_samples_split: int=2, min_samples_leaf: int=1) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/tree/decision_tree_regressor.py:11 |
| `_TreeNode` | class | `class _TreeNode(is_leaf: bool=True, feature: int \| None=None, threshold: float \| None=None, left: '_TreeNode \| None'=None, right: '_TreeNode \| None'=None, value=None)` | LunarLearn/ml/tree/utils.py:18 |

#### `LunarLearn.ml.ensemble`
<sub>LunarLearn/ml/ensemble/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `AdaBoostClassifier` | class | `class AdaBoostClassifier(n_estimators: int=50, learning_rate: float=1.0, max_depth: int=1, eps: float=1e-12) *(bases: Estimator, ClassifierMixin)*` | LunarLearn/ml/ensemble/adaboost_classifier.py:13 |
| `AdaBoostRegressor` | class | `class AdaBoostRegressor(n_estimators: int=50, learning_rate: float=1.0, max_depth: int=3, eps: float=1e-12) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/ensemble/adaboost_regressor.py:12 |
| `GradientBoostingClassifier` | class | `class GradientBoostingClassifier(n_estimators: int=100, learning_rate: float=0.1, max_depth: int \| None=3, min_samples_split: int=2, min_samples_leaf: int=1, eps: float=1e-12) *(bases: Estimator, ClassifierMixin)*` | LunarLearn/ml/ensemble/gradient_boosting_classifier.py:13 |
| `GradientBoostingRegressor` | class | `class GradientBoostingRegressor(n_estimators: int=100, learning_rate: float=0.1, max_depth: int \| None=3, min_samples_split: int=2, min_samples_leaf: int=1) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/ensemble/gradient_boosting_regressor.py:11 |
| `RandomForestClassifier` | class | `class RandomForestClassifier(n_estimators: int=100, max_depth: int \| None=None, min_samples_split: int=2, min_samples_leaf: int=1, max_features='sqrt', bootstrap: bool=True) *(bases: Estimator, ClassifierMixin)*` | LunarLearn/ml/ensemble/random_forest_classifier.py:12 |
| `RandomForestRegressor` | class | `class RandomForestRegressor(n_estimators: int=100, max_depth: int \| None=None, min_samples_split: int=2, min_samples_leaf: int=1, max_features='sqrt', bootstrap: bool=True) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/ensemble/random_forest_regressor.py:12 |

#### `LunarLearn.ml.svm`
<sub>LunarLearn/ml/svm/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `LinearSVC` | class | `class LinearSVC(reg: float=0.0001, lr: float=0.01, n_epochs: int=1000, fit_intercept: bool=True) *(bases: Estimator, ClassifierMixin)*` | LunarLearn/ml/svm/linear_svc.py:11 |
| `LinearSVR` | class | `class LinearSVR(reg: float=0.0001, eps: float=0.1, lr: float=0.01, n_epochs: int=1000, fit_intercept: bool=True) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/svm/linear_svr.py:10 |

#### `LunarLearn.ml.naive_bayes`
<sub>LunarLearn/ml/naive_bayes/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BernoulliNB` | class | `class BernoulliNB(alpha: float=1.0, binarize: float \| None=0.0, eps: float=1e-09) *(bases: Estimator, ClassifierMixin)*` | LunarLearn/ml/naive_bayes/bernoulli_nb.py:11 |
| `GaussianNB` | class | `class GaussianNB(eps: float=1e-09) *(bases: Estimator, ClassifierMixin)*` | LunarLearn/ml/naive_bayes/gaussian_nb.py:12 |
| `MultinomialNB` | class | `class MultinomialNB(alpha: float=1.0, eps: float=1e-12) *(bases: Estimator, ClassifierMixin)*` | LunarLearn/ml/naive_bayes/multinomial_nb.py:11 |

#### `LunarLearn.ml.neighbors`
<sub>LunarLearn/ml/neighbors/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BaseKNeighbors` | class | `class BaseKNeighbors(n_neighbors: int=5) *(bases: Estimator)*` | LunarLearn/ml/neighbors/base_kneightbors.py:9 |
| `KNNClassifier` | class | `class KNNClassifier(n_neighbors: int=5) *(bases: BaseKNeighbors, ClassifierMixin)*` | LunarLearn/ml/neighbors/knnclassifier.py:11 |
| `KNNRegressor` | class | `class KNNRegressor(n_neighbors: int=5) *(bases: BaseKNeighbors, RegressorMixin)*` | LunarLearn/ml/neighbors/knnregressor.py:10 |

#### `LunarLearn.ml.cluster`
<sub>LunarLearn/ml/cluster/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `GaussianMixture` | class | `class GaussianMixture(n_components: int=1, max_iter: int=100, tol: float=0.001, reg_covar: float=1e-06) *(bases: Estimator, ClusterMixin)*` | LunarLearn/ml/cluster/gaussian_mixture.py:12 |
| `KMeans` | class | `class KMeans(n_clusters: int=8, max_iter: int=300, tol: float=0.0001, n_init: int=10, init: str='k-means++') *(bases: Estimator, ClusterMixin)*` | LunarLearn/ml/cluster/kmeans.py:10 |
| `MiniBatchKMeans` | class | `class MiniBatchKMeans(n_clusters: int=8, batch_size: int=100, max_iter: int=100, tol: float=0.001, init: str='k-means++') *(bases: Estimator, ClusterMixin)*` | LunarLearn/ml/cluster/mini_batch_kmeans.py:11 |

#### `LunarLearn.ml.decomp`
<sub>LunarLearn/ml/decomp/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `IncrementalPCA` | class | `class IncrementalPCA(n_components: int \| None=None) *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/decomp/incremental_pca.py:10 |
| `LDA` | class | `class LDA(n_components: int \| None=None, reg_cov: float=1e-06) *(bases: Estimator, ClassifierMixin, TransformMixin)*` | LunarLearn/ml/decomp/lda.py:13 |
| `PCA` | class | `class PCA(n_components: int \| None=None, whiten: bool=False) *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/decomp/pca.py:10 |

#### `LunarLearn.ml.recommender`
<sub>LunarLearn/ml/recommender/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BiasedMF` | class | `class BiasedMF(n_users: int \| None=None, n_items: int \| None=None, n_factors: int=32, lr: float=0.01, reg_factors: float=0.0, reg_bias: float=0.0, n_epochs: int=10, shuffle: bool=True, init_std: float=0.01, min_rating: float \| None=None, max_rating: float \| None=None) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/recommender/biased_mf.py:13 |
| `MatrixFactorization` | class | `class MatrixFactorization(n_users: int \| None=None, n_items: int \| None=None, n_factors: int=32, lr: float=0.01, reg: float=0.0, n_epochs: int=10, shuffle: bool=True, init_std: float=0.01, min_rating: float \| None=None, max_rating: float \| None=None) *(bases: Estimator, RegressorMixin)*` | LunarLearn/ml/recommender/matrix_factorization.py:13 |

#### `LunarLearn.ml.preprocessing`
<sub>LunarLearn/ml/preprocessing/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `PolynomialFeatures` | class | `class PolynomialFeatures(degree: int=2, include_bias: bool=True, interaction_only: bool=False) *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/preprocessing/features.py:10 |
| `LabelEncoder` | class | `class LabelEncoder() *(bases: Estimator)*` | LunarLearn/ml/preprocessing/features.py:141 |
| `OneHotEncoder` | class | `class OneHotEncoder(dtype=None) *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/preprocessing/features.py:193 |
| `Imputer` | class | `class Imputer(strategy: str='mean', fill_value=None) *(bases: Estimator)*` | LunarLearn/ml/preprocessing/imputer.py:9 |
| `Normalizer` | class | `class Normalizer(norm: str='l2') *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/preprocessing/normalization.py:9 |
| `Binarizer` | class | `class Binarizer(threshold: float=0.0) *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/preprocessing/normalization.py:48 |
| `StandardScaler` | class | `class StandardScaler(with_mean: bool=True, with_std: bool=True) *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/preprocessing/scaling.py:9 |
| `MinMaxScaler` | class | `class MinMaxScaler(feature_range: tuple[float, float]=(0.0, 1.0)) *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/preprocessing/scaling.py:99 |
| `MaxAbsScaler` | class | `class MaxAbsScaler() *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/preprocessing/scaling.py:178 |
| `RobustScaler` | class | `class RobustScaler(with_centering: bool=True, with_scaling: bool=True, quantile_range: tuple[float, float]=(25.0, 75.0)) *(bases: Estimator, TransformMixin)*` | LunarLearn/ml/preprocessing/scaling.py:237 |

#### `LunarLearn.tokenizer`
<sub>LunarLearn/tokenizer/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `BPETokenizer` | class | `class BPETokenizer(type='bytes', vocab_size=32000, regex_pattern=None, lowercase=True, add_special_tokens=True, freq_threshold=None)` | LunarLearn/tokenizer/bpe.py:6 |
| `UnigramTokenizer` | class | `class UnigramTokenizer(vocab_size=32000, max_vocab_mul=10, max_len=10, regex_pattern=None, lowercase=True, add_special_tokens=True, freq_threshold=None, prune_ratio=0.1)` | LunarLearn/tokenizer/unigram.py:8 |
| `get_regex` | function | `def get_regex(preset: str) -> str` | LunarLearn/tokenizer/utlis.py:20 |
| `build_regex` | function | `def build_regex(*, keep_whitespace: bool=True, leading_space: bool=True, split_contractions: bool=True, split_letters: bool=True, split_digits: bool=True, split_punct: bool=True, split_newlines: bool=False, number_grouping: int \| None=None, unicode: bool=True, case_insensitive_contractions: bool=False) -> Optional[PatternPack]` | LunarLearn/tokenizer/utlis.py:28 |
| `compile_pattern` | function | `def compile_pattern(pack: PatternPack)` | LunarLearn/tokenizer/utlis.py:119 |

#### `LunarLearn.quantization`
<sub>LunarLearn/quantization/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `quantize_4bit` | function | `def quantize_4bit(tensor: Tensor, block_size: int=64) -> tuple[Tensor, Tensor, tuple]` | LunarLearn/quantization/utils.py:88 |
| `dequantize_4bit` | function | `def dequantize_4bit(packed: Tensor, scales: Tensor, block_size: int=64, original_shape: tuple=None) -> Tensor` | LunarLearn/quantization/utils.py:130 |

#### `LunarLearn.utils`
<sub>LunarLearn/utils/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `bar` | submodule | re-exported subpackage/module `LunarLearn.utils.bar` | LunarLearn/utils/__init__.py:1 |
| `loggers` | submodule | re-exported subpackage/module `LunarLearn.utils.loggers` | LunarLearn/utils/__init__.py:2 |

#### `LunarLearn.utils.bar`
<sub>LunarLearn/utils/bar/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `bar` | class | `class bar(total_batches, epoch, epochs)` | LunarLearn/utils/bar/bar.py:4 |

#### `LunarLearn.utils.loggers`
<sub>LunarLearn/utils/loggers/__init__.py</sub>

| Name | Kind | Signature | Defined at |
|---|---|---|---|
| `GradsLogger` | class | `class GradsLogger(grad_log_mode='epoch', grad_log_every=1, per_layer=True, autosave=None, save_path='grads_logs', scaler=None)` | LunarLearn/utils/loggers/grads_logger.py:12 |
| `History` | class | `class History()` | LunarLearn/utils/loggers/history.py:9 |

---

## 4. Internal module dependency graph

Built by resolving every `import`/`from … import` statement in all 389 files to a
module path (relative imports resolved against the containing package; `from pkg import name`
also resolved to `pkg.name` when that is itself a module). 593 top-level and 29
function-local intra-package import statements.

### 4.1 Subsystem-level graph

Edges between top-level subsystems, with the statements that cause the non-obvious ones:

```
                          ┌──────────────┐
              ┌──────────►│ core.backend │◄────────────┐   (xp / dtype / device;
              │           └──────────────┘             │    imported by ~all modules)
              │                                        │
   ┌──────────┴───┐  Stateful   ┌────┐  Tensor, ops ┌──┴────┐
   │ core.tensor  │────────────►│ nn │◄─────────────│ train │
   │              │◄────────────│    │─────────────►│       │
   └──────┬───────┘   Tensor    └────┘  LoRAParameter└───┬───┘
          │ dispatch_amp                 yolo_decode     │
          ▼                                              │ amp, History, bar
   ┌──────────┐◄─────────────────────────────────────────┘
   │   amp    │
   └────┬─────┘
        │ Tensor
        ▼
   ┌──────────┐
   │   core   │
   └──────────┘

   data ──► core, core.backend                     (no reverse edge)
   ml   ──► core, core.backend, core.tensor, amp,
            nn.optim.optimizers, train.metrics     (no reverse edge)
   quantization ──► core, core.backend, nn         (no reverse edge)
   utils ──► core, core.backend                    (train ──► utils)
   tokenizer ──► nothing                           (fully independent)
```

Complete subsystem edge list:

| From | To |
|---|---|
| `amp` | `core` |
| `core` | `amp`, `nn` |
| `data` | `core` |
| `ml` | `amp`, `core`, `nn`, `train` |
| `nn` | `amp`, `core`, `train` |
| `quantization` | `core`, `nn` |
| `train` | `amp`, `core`, `nn`, `utils` |
| `utils` | `core` |
| `tokenizer` | — |

`core.backend.backend` is the single most-imported module in the codebase
(`import LunarLearn.core.backend.backend as backend` appears at line 1 of most files);
it has no intra-package dependencies of its own except `core/backend/config.py`.

### 4.2 Cycles

Tarjan SCC over the full module graph finds **7 strongly connected components** of
size > 1:

| Size | Members | Nature |
|---|---|---|
| 173 | all of `core.tensor`, `amp`, `nn.*` (layers, transformer, attention, regularizers, resblocks, inception, optim.optimizers, optim.schedulers, loss, normalization, deepsupervision, activations), `train.finetuning.*`, `train.models.detection.utils` | genuine cross-subsystem cycle — see below |
| 26 | `train.metrics` + its 26 metric modules | package ↔ own submodule |
| 5 | `data.dataloader` + `collate`, `dataloader`, `datasets`, `utils` | package ↔ own submodule |
| 3 | `ml.cluster` + `gaussian_mixture`, `mini_batch_kmeans` | package ↔ own submodule |
| 3 | `ml.neighbors` + `knnclassifier`, `knnregressor` | package ↔ own submodule |
| 2 | `data.synthetic` + `make_imbalanced_classification` | package ↔ own submodule |
| 2 | `nn.gans` + `gan` | package ↔ own submodule |

**Every one of these disappears when package↔submodule edges are removed** — recomputing
SCCs on the graph with `pkg → pkg.sub` and `pkg.sub → pkg` edges deleted yields **0
SCCs of size > 1**. In other words there are no cycles between sibling modules; all
cycles are mediated by a package `__init__.py` re-export. That does not make them
harmless — §1 shows the largest one is what actually breaks the import — but it does
mean they are fixable at the `__init__` layer rather than by restructuring modules.

#### The 173-module SCC — the four edges that weld it together

| Edge | Statement | Scope |
|---|---|---|
| `core.tensor.tensor` → `nn` | [`from LunarLearn.nn import Stateful`](LunarLearn/core/tensor/tensor.py:2) | module-level — **this is the one that breaks the import** |
| `core.tensor.parameter` → `nn` | [`from LunarLearn.nn import Stateful`](LunarLearn/core/tensor/parameter.py:3) | module-level |
| `core.tensor.ops` → `amp` | [`from LunarLearn.amp import dispatch_amp`](LunarLearn/core/tensor/ops.py:4) — and back via [`amp/loss_scaler.py:1-2`](LunarLearn/amp/loss_scaler.py:1) `import LunarLearn.core` / `from LunarLearn.core import Tensor` | module-level, both directions |
| `nn.transformer.multihead_attention` → `train.finetuning` | [`from LunarLearn.train.finetuning import LoRAParameter`](LunarLearn/nn/transformer/multihead_attention.py:6) — and back via `train/finetuning/lora.py:2` `from LunarLearn.nn.layers import BaseLayer, Dense` | module-level, both directions |
| `nn.loss.loss` → `train.models.detection.utils` | [`from LunarLearn.train.models.detection.utils import yolo_decode`](LunarLearn/nn/loss/loss.py:313) — and back via `train/models/detection/train_yolo.py:2` `from LunarLearn.nn.loss import YOLOLoss` | **function-local** (deferred) — a graph cycle but not an import-time one |

The `Stateful` edges are avoidable as written: `nn/stateful.py` has no imports at all,
so `from LunarLearn.nn.stateful import Stateful` would cost nothing, while
`from LunarLearn.nn import Stateful` drags in the entire `nn` package.

#### Two package↔submodule cycles that would fail on ordering

These are order-dependent: a submodule imports a name from its own package `__init__`
that the `__init__` has not bound yet at that point.

- [`nn/gans/__init__.py:1`](LunarLearn/nn/gans/__init__.py:1) imports `.gan` first, but
  [`gan.py:3`](LunarLearn/nn/gans/gan.py:3) does `from LunarLearn.nn.gans import GANLoss, sample_noise, gradient_penalty`
  — those are bound on `__init__` lines 4, 9 and 12. `GANLoss` is not defined yet when line 1 runs.
- [`ml/cluster/__init__.py:1`](LunarLearn/ml/cluster/__init__.py:1) imports `.gaussian_mixture`
  first, but [`gaussian_mixture.py:3`](LunarLearn/ml/cluster/gaussian_mixture.py:3) does
  `from LunarLearn.ml.cluster import KMeans`, bound on `__init__` line 2.

The equivalents in `train.metrics`, `ml.neighbors`, `ml.ensemble` and `data.synthetic`
happen to be ordered correctly (dependency listed before dependent) and would work.

#### Directory-level mutual dependencies

One pair is mutual between *different* subsystems rather than parent/child:

```
LunarLearn/nn/loss  <->  LunarLearn/train/models/detection
```

`YOLOLoss` lives in `nn/loss/loss.py` and calls `yolo_decode` from
`train/models/detection/utils.py`; `train/models/detection/train_yolo.py` imports
`YOLOLoss` back. The detection box math is split across the two subsystems.

### 4.3 Imports pointing at modules that do not exist

Five modules contain imports whose targets are absent from the tree:

| Module | Bad targets |
|---|---|
| [`core/engine/__init__.py`](LunarLearn/core/engine/__init__.py) | 35 statements importing from `LunarLearn.engine.engine` (the module is at `LunarLearn.core.engine.engine`) |
| [`core/engine/engine.py`](LunarLearn/core/engine/engine.py) | `LunarLearn.initializations`, `.activations`, `.loss`, `.fusion`, `.lr_decay`, `.regularizers`, `.layers`, `.backend`, `.tensor` — all top-level paths from a pre-refactor flat layout |
| [`amp/loss_scaler.py:21`](LunarLearn/amp/loss_scaler.py:21) | `from LunarLearn.engine import serialize_value` (function-local, inside `get_config`) |
| [`utils/loggers/history.py:34`](LunarLearn/utils/loggers/history.py:34) | `from LunarLearn.engine import serialize_value` (function-local) |
| [`nn/optim/schedulers/__init__.py:6`](LunarLearn/nn/optim/schedulers/__init__.py:6) | `from cyclic_lr import CyclicLR` — missing leading dot |

Plus [`core/tensor/tensor.py:3,23`](LunarLearn/core/tensor/tensor.py:3) (`from ops`,
`from utils`) covered in §1.

Note that `serialize_value` *is* defined, at
[`core/engine/engine.py:690`](LunarLearn/core/engine/engine.py:690) — the two callers
reference it by its old flat path. So `BaseLossScaler.get_config()` and
`History`'s serializer are both dead paths at runtime even once the package imports.

### 4.4 Modules with no importers

Never imported by any `__init__.py` and never imported by any other module — i.e. not
reachable through the package API and not used internally:

| Module | Lines |
|---|---|
| `core/backend/context.py` | 127 |
| `core/engine/__init__.py` | 35 |
| `core/engine/engine.py` | 816 |
| `data/synthetic/train_test_split_interactions.py` | 47 |
| `nn/layers/conv2d.py` | 230 |
| `nn/layers/conv2d_transpose.py` | 196 |
| `nn/layers/spectralnorm.py` | 43 |
| `nn/optim/schedulers/cyclic_lr.py` | 51 |
| `quantization/quantization.py` | 31 |
| `quantization/quantized_model.py` | 38 |
| `train/models/detection/faster_rcnn.py` | 385 |
| `train/models/detection/train_yolo.py` | 84 |
| `train/models/hybrid/train_clip.py` | 57 |
| `train/models/vision/googlenet.py` | 179 |
| `train/models/vision/swin.py` | 69 |
| `train/scripts/train_dino.py` | 49 |

(Also the top-level `__init__.py` files of `data`, `ml`, `train`, `utils`,
`quantization`, `tokenizer`, `train/models/detection`, `train/models/diffusion` —
expected, they are the entry points nothing else imports.)

`train_yolo.py`, `train_clip.py` and `train_dino.py` are runnable scripts, so having
no importers is correct for them. The rest are analysed in §5.

### 4.5 Internal-only modules (used, but not in any public API)

Imported by sibling modules but never re-exported through an `__init__.py`:

| Module | Lines | Used by |
|---|---|---|
| `ml/base.py` | 65 | every `ml/*` estimator (`Estimator` + the four mixins) |
| `ml/{decomp,ensemble,naive_bayes,recommender,svm}/utils.py` | 22–49 | their own subpackage |
| `ml/tree/utils.py` | 32 | *(also public — `_TreeNode` is in `ml.tree.__all__`)* |
| `data/augmentation/utils.py` | 537 | all four augmentation modality modules |
| `data/datasets/utils.py` | 195 | `data/datasets/datasets.py` |
| `data/synthetic/utils.py` | 570 | 30+ `make_*` generators |
| `data/dataloader/utils.py` | 305 | *(also public — `random_split`, `split_dataset_by_indices`)* |
| `nn/transformer/utils/masks.py` | 66 | `swin_block`, `transformer` |
| `nn/transformer/utils/positional_encoding.py` | 41 | 4 attention kernels |
| `train/models/detection/utils.py` | 678 | `yolo`, `faster_rcnn`, `train_yolo`, and `nn/loss/loss.py` |

`nn/transformer/utils/` has no `__init__.py`, unlike every other directory in the
package. It resolves as an implicit namespace package, which is why the imports work.

---

## 5. Subsystems

Ten subsystems, ordered by dependency depth. Line counts are of `.py` files only.

### 5.1 `core.backend` — device and precision substrate
`LunarLearn/core/backend/` — 4 files, **490 lines**
- `backend.py` (304) — binds `xp` to numpy or cupy; global `DTYPE`, `COMPUTE_DTYPE`,
  mixed-precision flag, loss scale, memory safety factor, seed, grad-enabled flag; the
  18 setters/getters re-exported as `LunarLearn.core`'s public device API.
- `config.py` (56) — `lunar_config.yaml` loader + argparse CLI overrides.
- `context.py` (126) — `gpu_scope`, `mixed_precision`, `no_grad` context managers.
  **Not imported anywhere** (§4.4); nothing re-exports these.
- `__init__.py` (0) — empty, so `core.backend` exposes nothing; every consumer reaches
  past it with `import LunarLearn.core.backend.backend as backend`.

### 5.2 `core.tensor` — autograd engine
`LunarLearn/core/tensor/` — 5 files, **6,354 lines** (the single largest subsystem)
- `ops.py` (4,123) — the op library: arithmetic, comparison, logical, linalg, shape,
  reductions, conv/pool primitives, each with its backward rule; dispatches through
  `amp.dispatch_amp`.
- `utils.py` (1,520) — `ensure_tensor`, broadcasting/dtype promotion, topological sort
  and graph tracing, `checkpoint`, im2col/col2im (forward and transpose), `upsample`,
  `RecurrentDropout`.
- `tensor.py` (513) — the `Tensor` class. Contains both §1 blockers.
- `parameter.py` (161) — `Parameter`: master/compute copies for mixed precision, grad slot.

### 5.3 `amp` — mixed precision
`LunarLearn/amp/` — 3 files, **334 lines**
- `amp.py` (159) — per-op allow/deny/promote dispatch.
- `loss_scaler.py` (161) — `BaseLossScaler`, `StaticLossScaler`, `DynamicLossScaler`
  (backoff/growth on inf-nan). `get_config` calls a dead `LunarLearn.engine` path (§4.3).

### 5.4 `nn` — network building blocks
`LunarLearn/nn/` — 171 files, **10,616 lines**
| Group | Path | Files | Lines |
|---|---|---|---|
| root (Stateful, Module, containers) | `nn/*.py` | 4 | 560 |
| layers | `nn/layers/` | 46 | 3,590 |
| optimizers | `nn/optim/optimizers/` | 25 | 1,362 |
| schedulers | `nn/optim/schedulers/` | 24 | 939 |
| regularizers | `nn/regularizers/` | 21 | 897 |
| transformer (+ attention, utils) | `nn/transformer/**` | 18 | 1,086 |
| loss | `nn/loss/` | 2 | 410 |
| activations | `nn/activations/` | 2 | 371 |
| resblocks | `nn/resblocks/` | 8 | 366 |
| gans | `nn/gans/` | 4 | 267 |
| inception | `nn/inception/` | 6 | 260 |
| initializations | `nn/initializations/` | 2 | 191 |
| normalization (weight reparam.) | `nn/normalization/` | 3 | 121 |
| lr_finder | `nn/optim/lr_finder/` | 2 | 117 |
| deepsupervision | `nn/deepsupervision/` | 3 | 70 |
| `optim/__init__.py` | `nn/optim/` | 1 | 9 |

Note `nn/gans/` is not re-exported by `nn/__init__.py` — reachable only as
`LunarLearn.nn.gans`.

### 5.5 `train` — training loop and reference models
`LunarLearn/train/` — 83 files, **7,390 lines** (plus an empty `train/models/__init__.py`)
| Group | Path | Files | Lines |
|---|---|---|---|
| model zoo — vision | `train/models/vision/` | 13 | 1,793 |
| model zoo — detection | `train/models/detection/` | 5 | 1,409 |
| metrics | `train/metrics/` | 28 | 1,773 |
| model zoo — nlp | `train/models/nlp/` | 5 | 546 |
| model zoo — segmentation | `train/models/segmentation/` | 3 | 332 |
| model zoo — hybrid | `train/models/hybrid/` | 4 | 237 |
| model zoo — diffusion | `train/models/diffusion/` | 2 | 220 |
| Trainer | `train/trainer.py` (+`__init__`) | 2 | 222 |
| finetuning | `train/finetuning/` | 6 | 219 |
| gradient_processor | `train/gradient_processor/` | 2 | 205 |
| callbacks | `train/callbacks/` | 4 | 178 |
| freezemanager | `train/freezemanager/` | 2 | 89 |
| scheduler_manager | `train/scheduler_manager/` | 2 | 76 |
| scripts | `train/scripts/` | 2 | 49 |
| utils | `train/utils/` | 2 | 42 |

`Trainer` (201 lines) is thin: it defers `History`, `bar` and `amp` to function-local
imports at [`trainer.py:73-76`](LunarLearn/train/trainer.py:73). `TODO.txt` lists
metrics, FreezeManager and save/load as not yet wired into it.

### 5.6 `data` — datasets, loading, augmentation, synthesis
`LunarLearn/data/` — 54 files, **11,850 lines**
| Group | Path | Files | Lines |
|---|---|---|---|
| synthetic generators | `data/synthetic/` | 37 | 4,145 |
| augmentation | `data/augmentation/` | 7 | 2,675 |
| dataloader + datasets + splits | `data/dataloader/` | 6 | 2,634 |
| real dataset loaders | `data/datasets/` | 3 | 2,383 |

Depends only on `core`/`core.backend`; nothing depends on it. `data/dataloader/datasets.py`
(1,119) holds ~20 dataset classes; `data/datasets/datasets.py` (2,132) holds the 25
`load_*` functions.

### 5.7 `ml` — classical machine learning
`LunarLearn/ml/` — 51 files, **5,451 lines**
| Group | Path | Files | Lines |
|---|---|---|---|
| ensemble | `ml/ensemble/` | 8 | 957 |
| preprocessing | `ml/preprocessing/` | 5 | 800 |
| cluster | `ml/cluster/` | 4 | 627 |
| tree | `ml/tree/` | 4 | 591 |
| decomp | `ml/decomp/` | 5 | 563 |
| recommender | `ml/recommender/` | 4 | 470 |
| linear | `ml/linear/` | 6 | 372 |
| svm | `ml/svm/` | 4 | 372 |
| naive_bayes | `ml/naive_bayes/` | 5 | 359 |
| neighbors | `ml/neighbors/` | 4 | 252 |
| base + `__init__` | `ml/*.py` | 2 | 88 |

Mostly self-contained on `core.backend`; three outward edges only —
`ml/base.py` → `train.metrics` (for `score()`), `ml/linear/logistic_regression.py` →
`nn.optim.optimizers` and `amp`.

### 5.8 `tokenizer` — subword tokenization
`LunarLearn/tokenizer/` — 4 files, **691 lines**: `unigram.py` (307), `bpe.py` (240),
`utlis.py` (126, filename is misspelled). Zero intra-package dependencies — the only
subsystem that imports today.

### 5.9 `utils` — logging and progress
`LunarLearn/utils/` — 6 files, **578 lines**: `loggers/grads_logger.py` (289),
`loggers/history.py` (159), `bar/bar.py` (108). Used only by `Trainer`.

### 5.10 `quantization` — 4-bit quantization
`LunarLearn/quantization/` — 4 files, **264 lines**: `utils.py` (187) has the working
pack/unpack kernels; the other two are analysed in §6.

### 5.11 `core.engine` — superseded procedural engine
`LunarLearn/core/engine/` — 2 files, **851 lines**. Analysed in §6.

---

## 6. Unclear / needs an owner's decision

Modules where the contents do not support assigning a purpose within the current
architecture. Listed with what was observed rather than a guess.

**`core/engine/` (851 lines)** — `engine.py` implements a complete procedural NN
(`forward_propagation`, `backward_propagation`, `initialize_layers`,
`compute_loss_derivative`, `learning_rate_decay`, `im2col`, `fuse`, `serialize_value`,
`load_from_config`) against imports that no longer exist: `LunarLearn.layers`,
`.loss`, `.activations`, `.initializations`, `.regularizers`, `.lr_decay`, `.fusion`,
`.tensor`, `.backend`. Its `__init__.py` imports from `LunarLearn.engine.engine`, i.e.
the path the package had before it was moved under `core/`. Nothing imports it. It
functionally overlaps `core/tensor` + `nn` + `nn/optim`. **But** two live modules
(`amp/loss_scaler.py`, `utils/loggers/history.py`) still call `serialize_value` from
the old path, so deleting it without replacing that function would break `get_config`
on loss scalers and history. Observed, not concluded: this reads as pre-refactor code,
but it is the only definition of `serialize_value` / `load_from_config` /
`object_from_config` in the tree.

**`nn/layers/conv2d.py` (230) and `nn/layers/conv2d_transpose.py` (196)** — each defines
a standalone `Conv2D` / `Conv2DTranspose` on `BaseLayer`. `nn/layers/__init__.py` exports
same-named classes from `conv_nd.py` / `conv_transpose_nd.py`, which define generic
`ConvND` / `ConvTransposeND` bases plus 1D/2D/3D subclasses. Nothing imports the two
standalone files. The standalone `Conv2D.__init__` signature
([`conv2d.py:59`](LunarLearn/nn/layers/conv2d.py:59)) is character-for-character
identical to the exported `Conv2D`'s, so they are interchangeable at the call site.
Whether these are the superseded originals or a deliberate 2D-specific fast path is
not determinable from their contents — neither file carries a comment either way.

**`nn/layers/spectralnorm.py` (43)** — a third `SpectralNorm`. The other two are
`nn/normalization/spectralnorm.py` (wraps a `Parameter`, exported) and
`nn/regularizers/spectralnorm.py` (a `BaseRegularizer` penalty, exported). This one is
a `BaseLayer` that wraps a *layer* and does power iteration in `initialize`. Not
imported, not exported. `TODO.txt` line 23 lists "spectralnorm layer" as outstanding,
which suggests it is unfinished rather than superseded — but that is inference from the
TODO, not from the file.

**`quantization/quantization.py` (31)** — defines `quantization_autocast`, decorated
with nothing despite `from contextlib import contextmanager` on line 1 and `yield` in
the body (so calling it returns a generator, not a context manager). References an
undefined global `model` at `for param in model.parameters()`, and
`Tensor._activation_hooks`, which is not defined on `Tensor`. Comments read
"Assume you have global activation hooks like in your sort/searchsorted" and
"customize to your lib". Not imported. `TODO.txt` line 38: "finish quantization".

**`quantization/quantized_model.py` (38)** — `QuantizedModel(Module)`, wrapping a model
with `quantize_4bit`/`dequantize_4bit`. Line 8 reads `super.__init__()` (the class object,
not `super()`), which raises `TypeError` on every instantiation — so this has never been
run. Not imported or exported; `quantization/__init__.py` exports only the two kernels
from `utils.py`.

**`train/models/vision/googlenet.py` (179) and `swin.py` (69)** — define `GoogLeNet`,
and `Swin`/`SwinTiny`/`SwinSmall`/`SwinBase`, in the same style and with the same
`pretrained=` convention as their 11 exported siblings, but neither appears in
`train/models/vision/__init__.py`. `nn/transformer/swin_transformer.py` separately
exports a `SwinTransformer`, so `swin.py` may be redundant with it; `googlenet.py` has
no counterpart anywhere. Absence from `__all__` with no other marker is the only
evidence, and it is equally consistent with "unfinished" and "forgotten".

**`train/models/detection/faster_rcnn.py` (385)** — `RPNHead`,
`RegionProposalNetwork`, `RoIAlign`, `FastRCNNHead`, `FasterRCNN`. Substantial and
structurally complete; imports resolve; uses `train/models/detection/utils.py` like
`yolo.py` does. Simply not in `detection/__init__.py`, which exports `YOLOv3` only.

**`core/backend/context.py` (127)** — `gpu_scope`, `mixed_precision` and (per the file)
further scope managers that mutate `backend` module globals and restore them on exit.
Coherent and self-consistent, but unreferenced and not exported, while `core/__init__.py`
exports the equivalent *non*-scoped setters (`use_gpu`, `set_mixed_precision`).

**`data/synthetic/train_test_split_interactions.py` (47)** — a split helper for
user/item interaction matrices, sitting among 34 `make_*` generators, absent from
`data/synthetic/__init__.py`. Splitting utilities elsewhere live in
`data/dataloader/split.py`. `TODO.txt` line 8 ("implement model_search/split to general
dataloaders and datasets") suggests split code is mid-migration.

**`nn/optim/schedulers/cyclic_lr.py` (51)** — defines `CyclicLR` correctly; only the
missing dot in the `__init__` import (§4.3) makes it unreachable. Listed here only
because §4.4 flags it as importer-less for a reason unrelated to its own content.

**`train/scripts/` (49 lines, `train_dino.py`)** — the only file under a directory whose
`__init__.py` is empty, while three other runnable scripts (`train_yolo.py`,
`train_clip.py`) live inside `train/models/` next to the model definitions. Which
location is intended is not determinable.

**Non-Python files with no referent**: `LunarLearn/tekst.txt`, `LunarLearn/.DS_Store`,
`LunarLearn/nn/transformer/.DS_Store`, root `.DS_Store`. `lunar_config.yaml` *is*
referenced, by `core/backend/config.py:6`.
