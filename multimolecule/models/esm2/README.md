---
language: protein
tags:
  - Biology
  - Protein
  - Masked Language Modeling
license: agpl-3.0
datasets:
  - multimolecule/uniref
library_name: multimolecule
pipeline_tag: fill-mask
mask_token: <mask>
---

# ESM-2

Pre-trained model on protein sequences using a masked language modeling (MLM) objective.

## Disclaimer

This is an UNOFFICIAL implementation of the [Evolutionary-scale prediction of atomic-level protein structure with a language model](https://doi.org/10.1126/science.ade2574) by Zeming Lin, Halil Akin, Roshan Rao, Brian Hie, et al.

The OFFICIAL repository of ESM-2 is at [facebookresearch/esm](https://github.com/facebookresearch/esm).

> [!TIP]
> The MultiMolecule team has confirmed that the provided model and checkpoints are producing the same intermediate representations as the original implementation.

**The team releasing ESM-2 did not write this model card for this model so this model card has been written by the MultiMolecule team.**

## Model Details

ESM-2 is an encoder-only protein language model trained on millions of protein sequences in a self-supervised fashion. The model learns protein representations by predicting masked amino-acid tokens from sequence context. Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[multimolecule/esm2-15b](https://huggingface.co/multimolecule/esm2-15b)**: The ESM-2 model with 15 billion parameters.
- **[multimolecule/esm2-3b](https://huggingface.co/multimolecule/esm2-3b)**: The ESM-2 model with 3 billion parameters.
- **[multimolecule/esm2-650m](https://huggingface.co/multimolecule/esm2-650m)**: The ESM-2 model with 650 million parameters.
- **[multimolecule/esm2-150m](https://huggingface.co/multimolecule/esm2-150m)**: The ESM-2 model with 150 million parameters.
- **[multimolecule/esm2-35m](https://huggingface.co/multimolecule/esm2-35m)**: The ESM-2 model with 35 million parameters.
- **[multimolecule/esm2-8m](https://huggingface.co/multimolecule/esm2-8m)**: The ESM-2 model with 8 million parameters.

### Model Specification

<table>
<thead>
  <tr>
    <th>Variants</th>
    <th>Num Layers</th>
    <th>Hidden Size</th>
    <th>Num Heads</th>
    <th>Intermediate Size</th>
    <th>Num Parameters (M)</th>
    <th>FLOPs (G)</th>
    <th>MACs (G)</th>
    <th>Max Num Tokens</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>ESM-2-15B</td>
    <td>48</td>
    <td>5120</td>
    <td rowspan="2">40</td>
    <td>20480</td>
    <td>15129.11</td>
    <td>15724.06</td>
    <td>7859.82</td>
    <td rowspan="6">1026</td>
  </tr>
  <tr>
    <td>ESM-2-3B</td>
    <td>36</td>
    <td>2560</td>
    <td>10240</td>
    <td>2839.01</td>
    <td>2997.98</td>
    <td>1497.88</td>
  </tr>
  <tr>
    <td>ESM-2-650M</td>
    <td>33</td>
    <td>1280</td>
    <td rowspan="4">20</td>
    <td>5120</td>
    <td>651.05</td>
    <td>709.69</td>
    <td>354.34</td>
  </tr>
  <tr>
    <td>ESM-2-150M</td>
    <td>30</td>
    <td>640</td>
    <td>2560</td>
    <td>148.14</td>
    <td>171.83</td>
    <td>85.56</td>
  </tr>
  <tr>
    <td>ESM-2-35M</td>
    <td>12</td>
    <td>480</td>
    <td>1920</td>
    <td>33.50</td>
    <td>40.27</td>
    <td>20.01</td>
  </tr>
  <tr>
    <td>ESM-2-8M</td>
    <td>6</td>
    <td>320</td>
    <td>1280</td>
    <td>7.51</td>
    <td>9.68</td>
    <td>4.78</td>
  </tr>
</tbody>
</table>

### Links

- **Code**: [multimolecule.esm2](https://github.com/MultiMolecule/multimolecule/tree/master/multimolecule/models/esm2)
- **Data**: [UniRef](https://www.uniprot.org/help/uniref)
- **Paper**: [Evolutionary-scale prediction of atomic-level protein structure with a language model](https://doi.org/10.1126/science.ade2574)
- **Developed by**: Zeming Lin, Halil Akin, Roshan Rao, Brian Hie, Zhongkai Zhu, Wenting Lu, Nikita Smetanin, Robert Verkuil, Ori Kabeli, Yaniv Shmueli, Allan dos Santos Costa, Maryam Fazel-Zarandi, Tom Sercu, Salvatore Candido, Alexander Rives
- **Model type**: Encoder-only Transformer with rotary position embeddings and GELU feed-forward blocks
- **Original Repository**: [facebookresearch/esm](https://github.com/facebookresearch/esm)

## Usage

The model file depends on the [`multimolecule`](https://multimolecule.danling.org) library. You can install it using pip:

```bash
pip install multimolecule
```

### Direct Use

#### Masked Language Modeling

You can use this model directly with a pipeline for masked language modeling:

```python
import multimolecule  # you must import multimolecule to register models
from transformers import pipeline

predictor = pipeline("fill-mask", model="multimolecule/esm2-650m")
output = predictor("MSK<mask>EELFTGVVPILVELDGDVNGHK")
```

#### Contact Prediction

You can use this model directly for contact prediction with [`Esm2ForPreTraining`][multimolecule.Esm2ForPreTraining]:

```python
from multimolecule import Esm2ForPreTraining, ProteinTokenizer


tokenizer = ProteinTokenizer.from_pretrained("multimolecule/esm2-650m")
model = Esm2ForPreTraining.from_pretrained("multimolecule/esm2-650m")

text = "MSKGEELFTGVVPILVELDGDVNGHK"
input = tokenizer(text, return_tensors="pt")

output = model(**input)
contacts = output.logits_contact.sigmoid()
```

### Downstream Use

#### Extract Features

Here is how to use this model to get the features of a given sequence in PyTorch:

```python
from multimolecule import Esm2Model, ProteinTokenizer


tokenizer = ProteinTokenizer.from_pretrained("multimolecule/esm2-650m")
model = Esm2Model.from_pretrained("multimolecule/esm2-650m")

text = "MSKGEELFTGVVPILVELDGDVNGHK"
input = tokenizer(text, return_tensors="pt")

output = model(**input)
```

#### Sequence Classification / Regression

> [!NOTE]
> This model is not fine-tuned for any specific task. You will need to fine-tune the model on a downstream task to use it for sequence classification or regression.

Here is how to use this model as backbone to fine-tune for a sequence-level task in PyTorch:

```python
import torch
from multimolecule import Esm2ForSequencePrediction, ProteinTokenizer


tokenizer = ProteinTokenizer.from_pretrained("multimolecule/esm2-650m")
model = Esm2ForSequencePrediction.from_pretrained("multimolecule/esm2-650m")

text = "MSKGEELFTGVVPILVELDGDVNGHK"
input = tokenizer(text, return_tensors="pt")
label = torch.tensor([1])

output = model(**input, labels=label)
```

#### Token Classification / Regression

> [!NOTE]
> This model is not fine-tuned for any specific task. You will need to fine-tune the model on a downstream task to use it for token classification or regression.

Here is how to use this model as backbone to fine-tune for a residue-level task in PyTorch:

```python
import torch
from multimolecule import Esm2ForTokenPrediction, ProteinTokenizer


tokenizer = ProteinTokenizer.from_pretrained("multimolecule/esm2-650m")
model = Esm2ForTokenPrediction.from_pretrained("multimolecule/esm2-650m")

text = "MSKGEELFTGVVPILVELDGDVNGHK"
input = tokenizer(text, return_tensors="pt")
label = torch.randint(2, (1, len(text)))

output = model(**input, labels=label)
```

#### Contact Classification / Regression

> [!NOTE]
> This model is not fine-tuned for any specific task. You will need to fine-tune the model on a downstream task to use it for contact classification or regression.

Here is how to use this model as backbone to fine-tune for a contact-level task in PyTorch:

```python
import torch
from multimolecule import Esm2ForContactPrediction, ProteinTokenizer


tokenizer = ProteinTokenizer.from_pretrained("multimolecule/esm2-650m")
model = Esm2ForContactPrediction.from_pretrained("multimolecule/esm2-650m")

text = "MSKGEELFTGVVPILVELDGDVNGHK"
input = tokenizer(text, return_tensors="pt")
label = torch.randint(2, (1, len(text), len(text)))

output = model(**input, labels=label)
```

## Training Details

ESM-2 used Masked Language Modeling (MLM) as the pre-training objective: taking a protein sequence, the model predicts amino-acid tokens that have been masked from the input sequence.

### Training Data

ESM-2 was trained on protein sequences from [UniRef](https://www.uniprot.org/help/uniref). The [released checkpoints](https://github.com/facebookresearch/esm#pre-trained-models) are listed as UR50/D (2021_04).

The training set contained approximately 138 million UniRef90 sequences in 43 million UniRef50 clusters. Each model saw approximately 65 million distinct sequences during pre-training.

For each training step, the authors sampled UniRef50 clusters uniformly, then sampled one UniRef90 sequence uniformly from each selected cluster.

Note that [`ProteinTokenizer`][multimolecule.ProteinTokenizer] will tokenize protein sequences using the MultiMolecule protein vocabulary for you.

### Training Procedure

#### Preprocessing

ESM-2 used masked language modeling (MLM) as the pre-training objective. The masking procedure is similar to the one used in BERT:

- Mask rate: 15%
- Replacement: `<mask>` for 80% of masked tokens
- Replacement: random token for 10% of masked tokens
- Replacement: unchanged token for 10% of masked tokens

Long protein sequences were randomly cropped to 1,024 tokens during pre-training.

#### Pre-training

The model was trained on 512 NVIDIA V100 GPUs.

- Batch size: 2,000,000 tokens (3,200,000 for ESM-2-15B)
- Steps: 500,000 (270,000 for ESM-2-15B)
- Optimizer: Adam(β1=0.9, β2=0.98, ε=1e-8)
- Learning rate: 4e-4 (1.6e-4 for ESM-2-15B)
- Learning rate scheduler: Linear
- Learning rate warm-up: 2,000 steps
- Learning rate minimum: 4e-5 (1.6e-5 for ESM-2-15B)
- Weight decay: 0.01 (0.1 for ESM-2-15B)
- Maximum Gradient Norm: 1.0 for ESM-2-3B and ESM-2-15B
- Distributed training: DDP for ESM-2-8M through ESM-2-650M, FSDP for ESM-2-3B and ESM-2-15B

## Citation

```bibtex
@article{Lin2023,
  title     = {Evolutionary-scale prediction of atomic-level protein structure with a language model},
  author    = {Lin, Zeming and Akin, Halil and Rao, Roshan and Hie, Brian and Zhu, Zhongkai and Lu, Wenting and Smetanin, Nikita and Verkuil, Robert and Kabeli, Ori and Shmueli, Yaniv and dos Santos Costa, Allan and Fazel-Zarandi, Maryam and Sercu, Tom and Candido, Salvatore and Rives, Alexander},
  journal   = {Science},
  volume    = {379},
  number    = {6637},
  pages     = {1123--1130},
  year      = {2023},
  month     = mar,
  doi       = {10.1126/science.ade2574},
  url       = {https://doi.org/10.1126/science.ade2574},
  publisher = {American Association for the Advancement of Science}
}
```

> [!NOTE]
> The artifacts distributed in this repository are part of the MultiMolecule project.
> If MultiMolecule supports your research, please cite the MultiMolecule project as follows:

```bibtex
@software{chen_2024_12638419,
  author    = {Chen, Zhiyuan and Zhu, Sophia Y.},
  title     = {MultiMolecule},
  doi       = {10.5281/zenodo.12638419},
  publisher = {Zenodo},
  url       = {https://doi.org/10.5281/zenodo.12638419},
  year      = 2024,
  month     = may,
  day       = 4
}
```

## Contact

Please use GitHub issues of [MultiMolecule](https://github.com/MultiMolecule/multimolecule/issues) for any questions or comments on the model card.

Please contact the authors of the [ESM-2 paper](https://doi.org/10.1126/science.ade2574) for questions or comments on the paper/model.

## License

This model implementation is licensed under the [GNU Affero General Public License](license.md).

For additional terms and clarifications, please refer to our [License FAQ](license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
