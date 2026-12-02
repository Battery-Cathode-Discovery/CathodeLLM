# CrystaLLM-π cathode fine-tuning

## GPU run analysis and conclusions

GPU run and screening from **23–26 November 2026**. [GPU run folder](CrystaLLM-pi-Cathode-GPU/) · [MatterSim results export](crystallm_mattersim_results/)

[Dataset](#3-dataset-and-preparation) · [Training](#4-model-and-gpu-training) · [Generation inputs](#5-how-the-gpu-generated-cifs) · [Structural results](#6-output-counts-and-structural-results) · [MatterSim](#7-mattersim-relaxation-and-screening) · [Property results](#8-did-prefix-learn-the-requested-properties) · [Checkpoints](#9-saved-weights-and-local-use) · [Conclusion](#10-conclusion)

## 1. Summary

We fine-tuned the pretrained CrystaLLM-π crystal language model on Energy-GNoME cathode candidates. A **crystallographic information file (CIF)** records a crystal’s cell, symmetry, and atomic sites. We trained two variants, **Domain** on cathode CIF text and **Prefix** on cathode CIF text paired with numerical properties. Each variant was trained with three seeds. The evaluation compared both variants with the original model and tested Prefix with correct and shuffled property inputs.

**The experiment succeeded at cathode domain adaptation.** With a known formula, Domain recovered **42–43 of 64 held-out structures within 10 attempts**, compared with **10 of 64** for the original model. Strict structural validity rose from **34.3% to 69.4%**. Domain was the strongest tested variant for formula-guided recovery.

**The three-property hypothesis was partially supported.** In generation without a formula, correct Prefix inputs increased the fraction of valid outputs containing the target’s working ion to **32.2%**, compared with **25.0%** for shuffled inputs. With the target ion required, **33 of 960 attempts** came within **20 mAh/g** of the requested theoretical capacity. When the capacity check allowed any supported ion in the output, **24 of 960** correct-Prefix attempts met both the capacity and MatterSim hull tolerances in the same CIF. Independent voltage and joint three-property results are pending.

Across the completed benchmark and discovery run, the models wrote **11,620 raw CIFs**. **7,368** passed the structural checks and **6,775** had MatterSim energies and relaxed CIFs. The six trained checkpoints are saved locally. Both variants also generated complete CIFs in a small Mac CPU test. [Structural results](crystallm_mattersim_results/results/structural_summary.json) · [Capacity results](crystallm_mattersim_results/results/capacity_summary.csv) · [MatterSim summary](crystallm_mattersim_results/results/sun_summary.csv) · [Saved checkpoints](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/)

## 2. What we wanted to test

1. **Domain adaptation.** Does fine-tuning on cathode candidates improve the model’s ability to generate valid crystal structures and recover known structures from their formulas?
2. **Property steering.** Does giving the model a target voltage, capacity, and discharged-state energy above hull change the structures it generates in the intended direction?
3. **Candidate screening.** Can the generated CIFs supply structures worth screening for stability and evaluating as possible cathodes?

The first question uses a held-out structure as a reference. The second requires independent property estimates on generated structures. The third uses structural checks and MatterSim to reduce the number of candidates that need further evaluation. [Experiment protocol](CrystaLLM-pi-Cathode-GPU/cathode_finetune/EXPERIMENT_PROCESS.md) · [CrystaLLM-π paper](https://arxiv.org/abs/2511.21299)

## 3. Dataset and preparation

The run used the **Energy-GNoME insertion-cathode release** at revision `19a73444729cf142aa46669a77fca675673b59c0`. The source tables contained **21,243 candidate–ion rows across nine ions**. One material can occur under multiple working-ion labels. After preparation, **18,270 rows representing 17,738 distinct material IDs** remained. All **2,973** recorded rejections exceeded the model’s 1,024-token CIF text limit. That excludes approximately **14.0%** of the source rows and limits the benchmark’s coverage of long CIFs.

The preparation code joined each candidate to its CIF by material ID within the ion table. It checked the property values, composition, working-ion presence, and site ordering. It then standardized and tokenized the CIF in the CrystaLLM-π text format. Rows sharing a material ID or reduced formula were grouped before splitting. I checked the three Parquet files and found **zero overlap in material IDs, reduced formulas, split-group IDs, and source CIF hashes** across the train, validation, and test partitions. The saved file hashes matched the manifest. This audit covers the fine-tuning split. Overlap with the original model’s pretraining corpus remains unmeasured. [Preparation code](CrystaLLM-pi-Cathode-GPU/cathode_finetune/energy_gnome.py) · [Dataset manifest](CrystaLLM-pi-Cathode-GPU/cathode_finetune/data/prepared_energy_gnome/dataset_manifest.json) · [Energy-GNoME paper](https://arxiv.org/abs/2411.10125)

| Working ion | Training rows | Validation rows | Test rows | Formula test targets | Property-only targets |
|---|---:|---:|---:|---:|---:|
| Al | 3,956 | 846 | 851 | 20 | 10 |
| Ca | 695 | 182 | 146 | 4 | 5 |
| Cs | 2,700 | 577 | 563 | 10 | 4 |
| K | 858 | 157 | 162 | 6 | 2 |
| Li | 240 | 76 | 59 | 0 | 1 |
| Mg | 424 | 91 | 99 | 1 | 1 |
| Na | 502 | 99 | 106 | 0 | 1 |
| Rb | 2,134 | 462 | 471 | 14 | 0 |
| Y | 1,283 | 246 | 285 | 9 | 8 |
| **Total** | **12,792** | **2,736** | **2,742** | **64** | **32** |

Al, Cs, and Rb accounted for **68.7%** of training rows. The formula test randomly drew 64 rows from the full test split using seed `20261119`, with no quotas by ion. Li and Na together accounted for 165 of 2,742 test rows. The chance of this 64-row draw missing both groups was approximately **1.8%**. This particular draw missed both, and every formula comparison reused that draw.

### What the three numeric labels mean

| Input | Source label | Meaning in this run | Training min–max |
|---|---|---|---:|
| Average voltage | `Average Voltage (V)` | Predicted average voltage versus the working-ion metal reference | 0.00614–8.69904 V |
| Gravimetric capacity | `Gravimetric capacity (mAh/g)` | Theoretical capacity assuming full extraction of the working ion, using its assigned charge and the discharged crystal mass | 4.75467–2,513.76366 mAh/g |
| Discharged-state hull energy | `Stability discharge (eV/atom)` | Energy-GNoME’s predicted energy above hull for the discharged candidate | 0–2.90904 eV/atom |

The scaler fit each minimum and maximum on training rows only, then transformed each input as `(value − min) / (max − min)`. Working ion remained a metadata field and a scoring reference. Prefix received the three normalized values as its numerical input. [Saved scaler](CrystaLLM-pi-Cathode-GPU/cathode_finetune/data/prepared_energy_gnome/scaler.json) · [Dataset label audit](CrystaLLM-pi-Cathode-GPU/cathode_finetune/audit/ENERGY_GNOME_REVIEW.md)

## 4. Model and GPU training

### Where Domain and Prefix came from

**Domain** is the local name for a CIF-text fine-tune using CrystaLLM-π’s standard GPT-2 architecture. The upstream project calls this architecture *unconditional* because it has no separate numerical property input. It can still take a formula as text. The upstream Alex-MP-20 text checkpoint is an example of the same general approach. Our Domain checkpoints started directly from `c-bone/CrystaLLM-pi_base`, the LeMaterial-pretrained model.

**Prefix** started independently from the same base weights. It added CrystaLLM-π’s learned Prefix encoder. The encoder mixes the three numerical inputs and produces **three extra key/value pairs per attention layer**. All three input values can affect all three virtual slots. During generation, each new CIF token can attend to these slots and the keys and values computed from preceding CIF text. Domain uses the regular text-token key/value cache. Prefix adds the learned property slots to that same mechanism.

The run follows CrystaLLM-π’s transfer learning and Prefix architecture, with a cathode-specific dataset, optimizer settings, grouped split, and a mean-per-CIF next-token loss. Both variants update their backbone weights. Prefix also updates the property encoder. In both cases the model learns to predict the next CIF token. Property conditioning is learned from the pairing of target values with CIFs during training. [CrystaLLM-π model descriptions](https://c-bone-ucl.github.io/CrystaLLM-pi/models/) · [Weight-loading code](CrystaLLM-pi-Cathode-GPU/cathode_finetune/pi_bridge.py) · [Prefix implementation](CrystaLLM-pi-Cathode-GPU/CrystaLLM-pi/_models/Prefix_model.py) · [GPU trainer](CrystaLLM-pi-Cathode-GPU/HPC/train_ddp.py)

### Configuration and completion

| Setting | Value |
|---|---|
| Starting model | `c-bone/CrystaLLM-pi_base` at revision `09d52e3dfc49b614e4ddc534b70e653d675f6147` |
| Backbone | GPT-2, 8 layers, 8 attention heads, embedding width 512, vocabulary 377 |
| CIF text context | 1,024 tokens. Prefix allocates three additional positions for property K/V slots |
| Prefix inputs and encoder | 3 numerical inputs, encoder hidden width 256, 3 virtual slots per layer |
| Run modes and training seeds | Domain and Prefix, each with seeds 42, 43, and 44 |
| Distributed training | 10 GPUs, microbatch 2 per GPU, 2 accumulation steps, effective global batch 40 |
| Optimizer and schedule | AdamW, backbone learning rate `5e-6`, Prefix encoder learning rate `1e-4`, weight decay 0.01 on eligible weights, cosine schedule, 5% warm-up |
| Objective | Next-token cross-entropy averaged within each CIF and then across CIFs. One CIF per sequence |
| Validation and checkpoint selection | Validate and save each epoch, select the lowest validation loss, early-stopping patience of 5 epochs |
| Completion | All six runs reached epoch 30 on 23 November under Slurm job `131063` |

Training ran sequentially across the six configurations, from **15:35:43 to 17:54:07** in the cluster log, about **2 h 18 min** elapsed. The saved weights use the best validation checkpoint for each configuration. The table gives the epoch at which that loss was observed in the training log.

| Checkpoint | Epoch 1 validation loss | Best validation loss | Best epoch |
|---|---:|---:|---:|
| `domain_42` | 0.299660 | 0.244889 | 30 |
| `domain_43` | 0.299929 | 0.244883 | 30 |
| `domain_44` | 0.299502 | 0.244770 | 25 |
| `prefix_42` | 0.308205 | 0.245500 | 28 |
| `prefix_43` | 0.307347 | 0.245443 | 28 |
| `prefix_44` | 0.307295 | 0.245410 | 30 |

Loss improved substantially between epoch 1 and the best checkpoint and was changing very little by the end. Validation loss measures CIF token prediction. Structure recovery and property errors measure separate outcomes, so those results drive the experimental conclusion. [GPU job log](CrystaLLM-pi-Cathode-GPU/HPC/logs/cllm-ddp-131063.out) · [Saved Prefix run spec](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/prefix_42/run_spec.json)

The cluster workflow prepared the environment, dataset, and base weights on the login node, then trained the six checkpoints with PyTorch distributed data parallelism. The evaluation job distributed the 24 comparison cases over GPU workers and ran the discovery example on one GPU. Stage and relaxation scripts handled MatterSim afterward in its separate environment. [Cluster workflow](CrystaLLM-pi-Cathode-GPU/HPC/README.md) · [MatterSim job script](CrystaLLM-pi-Cathode-GPU/HPC/03_mattersim_ehull.slurm)

## 5. How the GPU generated CIFs

The GPU evaluated four settings on the same two prompt modes. Each setting ran at each seed for **24 evaluation cases** total. For a given seed the two Prefix controls used the **same saved weights**. The shuffled input came from a different real training triple, with preference for a row whose working-ion label matched the held-out target. The target formula and generation budget stayed fixed in that comparison.

| Setting | Weights used | Formula-prompted input | Input without a formula |
|---|---|---|---|
| Base | Released `CrystaLLM-pi_base` | CIF header containing the held-out formula | `data_` |
| Domain | Saved `domain_42/43/44` | Same formula header | `data_` |
| Prefix, correct | Saved `prefix_42/43/44` | Same formula header plus requested property vector | `data_` plus requested property vector |
| Prefix, shuffled | Same saved Prefix weights | Same formula header plus a different property vector | `data_` plus a different property vector |

Each text prompt started with the model’s beginning-of-sequence token. A formula example from the test set was `data_[K8Al4Ni4F28]`. The brackets are part of the training text format and are stripped from the exported CIF. The formula comes from the header of the prepared target CIF, which can express a full cell composition, as in `K8Al4Ni4F28` for reduced formula `K2AlNiF7`. The evaluator uses the complete held-out structure afterward for structure matching.

- **Formula recovery.** The fixed random draw selected 64 held-out candidates. Each case sampled 10 completions per candidate, or **640 attempts**.
- **Property-only generation.** The evaluator selected 32 distinct observed target triples from 2,741 eligible test rows. It restricted each target value to the training range for that property and selected diverse triples in normalized space, starting near the median. Each case sampled 10 completions per target, or **320 attempts**. Appendix B records the triples.
- **Discovery example.** `prefix_42` generated **100** CIFs from `data_` and one target triple chosen near the center of the **training** property distribution. The requested values were **0.555108 V, 72.940833 mAh/g, and 0.005452 eV/atom**, represented to the encoder as approximately `[0.063152, 0.027177, 0.001874]`.

Generation used autoregressive sampling with **temperature 0.8, top-k 30, and top-p 0.95** and stopped at the end token or the remaining context limit. The benchmark wrote one raw CIF per attempt, then applied structural checks and saved the passing structures. The first evaluation job encountered a `token_type_ids` compatibility error in Prefix. The completed rerun removed that argument and produced the evaluated outputs used here. [Generation code](CrystaLLM-pi-Cathode-GPU/cathode_finetune/evaluate.py) · [Run orchestration](CrystaLLM-pi-Cathode-GPU/cathode_finetune/run_full.py) · [Completed evaluation log](CrystaLLM-pi-Cathode-GPU/HPC/logs/cllm-eval-131991.out)

## 6. Output counts and structural results

| Run | Raw CIF outputs | Structurally valid saved CIFs | Valid fraction | Generated CIFs with MatterSim results |
|---|---:|---:|---:|---:|
| Formula benchmark | 7,680 | 4,555 | 59.3% | 4,279 |
| Property-only benchmark | 3,840 | 2,749 | 71.6% | 2,437 |
| Discovery | 100 | 64 | 64.0% | 59 |
| **Total** | **11,620** | **7,368** | **63.4%** | **6,775** |

The benchmark totals combine base and fine-tuned models. **2,880** attempts used Base, **2,880** used Domain, and **5,860** used Prefix including discovery. Counts represent outputs per attempt and include repeated structures. In the discovery row, the 64 saved CIFs passed structural checks and contained at least one supported working ion in a compound.

**Strict structural validity** checks formula consistency, site multiplicity, bond-length reasonableness where evaluated, and agreement with the declared space group. **Composition match** requires the generated reduced composition to match the prompt’s reference. **Structure match** uses pymatgen’s `StructureMatcher` on strictly valid output against the held-out reference. **Recovery at 10** counts a target if at least one of its 10 attempts matched. [Validity checks](CrystaLLM-pi-Cathode-GPU/CrystaLLM-pi/_utils/validity.py) · [Raw evaluation outputs](CrystaLLM-pi-Cathode-GPU/cathode_finetune/evaluation_energy_gnome/) · [Structural summary](crystallm_mattersim_results/results/structural_summary.json)

### 6.1 Formula-prompted structure recovery

Per-attempt rates pool 1,920 logged attempts per setting. The recovery column reports counts out of 64 in seed order 42, 43, and 44.

| Model | Parsed | Strictly valid | Composition matched | Structure matched per attempt | Targets recovered within 10 |
|---|---:|---:|---:|---:|---:|
| Base | 84.27% | 34.32% | 72.76% | 10.47% | 10, 10, 10 |
| Domain | 96.82% | **69.38%** | **91.61%** | **51.04%** | **42, 43, 43** |
| Prefix, correct | 97.40% | 66.98% | 91.61% | 49.17% | 42, 42, 41 |
| Prefix, shuffled | 97.40% | 66.56% | 91.56% | 48.49% | 42, 42, 41 |

Domain gained **35.1 percentage points** in strict validity and recovered about **four times as many target structures** as Base. Correct and shuffled Prefix recovered the same number of targets in each seed. This supports the conclusion that fine-tuning on cathode CIFs drove most of the formula-recovery gain. A smaller budget also retained much of the observed performance. Using the **first five** attempts per target, Domain recovered **38, 40, and 40**, while Base recovered **9, 8, and 8**.

**Sampling overlap matters.** The evaluator derived per-attempt seeds by offsetting three nearby starting seeds. For adjacent Base runs, **576 of 640** formula attempts shared both the same prompt and sampling seed, and the corresponding raw CIFs were byte-identical. In the Base no-formula runs, **319 of 320** attempts overlapped for each adjacent pair. The three Domain and three Prefix models were independently trained, but the reported baseline rows share many draws and all models share the same target set. The pooled rates describe this run and should not be treated as independent replicate statistics. [Evaluation seed logic](CrystaLLM-pi-Cathode-GPU/cathode_finetune/evaluate.py) · [Saved generation records](CrystaLLM-pi-Cathode-GPU/cathode_finetune/evaluation_energy_gnome/)

### 6.2 Generation without a formula

| Model | Parsed | Strictly valid | Valid and contains the target’s working ion | MatterSim hull ≤ 0.10 eV/atom and contains the target’s ion |
|---|---:|---:|---:|---:|
| Base | 99.69% | **98.13%** | 62/960 (6.46%) | 15/960 (1.56%) |
| Domain | 94.58% | 64.27% | 107/960 (11.15%) | 52/960 (5.42%) |
| Prefix, correct | 93.33% | 59.48% | **309/960 (32.19%)** | **144/960 (15.00%)** |
| Prefix, shuffled | 95.00% | 64.48% | 240/960 (25.00%) | 131/960 (13.65%) |

Base wrote the highest fraction of structurally valid CIFs from the open header. Correct Prefix produced the highest fraction of outputs that were valid and contained the ion associated with the target. It also led on the combined ion-plus-hull screen. Ion presence is a composition check. Reversible insertion or extraction would require endpoint and reaction evaluation. [Per-output capacity and ion checks](crystallm_mattersim_results/results/capacity_check.csv) · [Per-output MatterSim results](crystallm_mattersim_results/results/sun_crystallm.csv)

## 7. MatterSim relaxation and screening

The pipeline staged **7,368 generated structures** and **95 distinct real target structures**. One real target appeared in both prompt modes, so the 64 formula targets and 32 property-only targets produced 95 distinct reference rows. The MatterGen evaluator relaxed structures with MatterSim and computed energy above the MatterGen reference hull. The export contains energies and relaxed CIFs for **6,775 generations and 90 references**. The other **593 generations and 5 references** were outside the available hull reference according to the staging flags.

| Mode and model | Attempts | Generated CIFs scored | Median hull energy (eV/atom) | Hull ≤ 0.10 eV/atom | Exported S.U.N. | Exported strict S.U.N. |
|---|---:|---:|---:|---:|---:|---:|
| Formula · Base | 1,920 | 637 | 0.0680 | 343 | 83 | 62 |
| Formula · Domain | 1,920 | 1,240 | −0.0027 | 1,128 | 187 | 76 |
| Formula · Prefix correct | 1,920 | 1,205 | −0.0025 | 1,088 | 183 | 73 |
| Formula · Prefix shuffled | 1,920 | 1,197 | −0.0023 | 1,076 | 185 | 76 |
| No formula · Base | 960 | 776 | 0.1982 | 231 | 144 | 144 |
| No formula · Domain | 960 | 568 | 0.0503 | 347 | 264 | 218 |
| No formula · Prefix correct | 960 | 530 | 0.0986 | 265 | 225 | 193 |
| No formula · Prefix shuffled | 960 | 563 | 0.0736 | 324 | 274 | 236 |
| Discovery · Prefix 42 | 100 | 59 | 0.0360 | 40 | 30 | 30 |

Domain increased the number of formula-prompted outputs below the 0.10 eV/atom cutoff from **343 to 1,128**. Without a formula, Domain increased that count from **231 to 347** and had the lowest median hull energy among the four settings. Correct Prefix trailed shuffled Prefix on overall no-formula hull-screen counts and led on the combined working-ion and hull criterion in Section 6.2. The results depend on the screening objective.

The export uses a **0.10 eV/atom screening cutoff**. The evaluator allows signed values below the reference hull. A negative value is relative to that computational reference. The exported **S.U.N.** flags are screening flags. The **strict** flag additionally excludes known fine-tune training matches and known formula-benchmark target matches. The audit found repeated structures among flagged outputs. For example, 108 formula Domain S.U.N. rows had already been marked as repeats within a generation run by the structural evaluator. Report the exported counts as screening results. A globally deduplicated and independently validated discovery count would require a fresh structure-matching pass across runs and additional reference checks. [MatterSim staging code](CrystaLLM-pi-Cathode-GPU/HPC/stage_mattersim.py) · [MatterGen evaluation](https://github.com/microsoft/mattergen#evaluation) · [Per-output screening export](crystallm_mattersim_results/results/sun_crystallm.csv) · [Screening summary](crystallm_mattersim_results/results/sun_summary.csv)

## 8. Did Prefix learn the requested properties?

### Theoretical capacity shows a signal

The capacity check first required a structurally valid compound containing the ion associated with the target. It then calculated theoretical gravimetric capacity from the amount of that ion, its assigned charge, and the discharged crystal mass. Recalculating this convention from the training compositions reproduced **all 12,792 training capacity labels within 1%**. This supports comparing the calculation with the dataset labels. It still represents the full-extraction assumption.

| No-formula setting | Capacity was scorable | Spearman ρ vs requested capacity | Mean absolute error (mAh/g) | Within ±20% of request, among scorable | Within ±20 mAh/g, out of all 960 |
|---|---:|---:|---:|---:|---:|
| Base | 62 | 0.301 | 340.27 | 6/62 (9.7%) | 6 |
| Domain | 107 | 0.410 | 332.00 | 11/107 (10.3%) | 11 |
| Prefix, correct | 309 | **0.584** | **260.09** | 43/309 (13.9%) | **33** |
| Prefix, shuffled | 240 | 0.248 | 330.26 | 36/240 (15.0%) | **33** |

Correct Prefix had higher rank correlation and lower mean absolute error against the request than shuffled Prefix in all three seeds. Shuffled Prefix’s output correlated more strongly with the capacity actually fed (**ρ = 0.393**) than with the original request (**ρ = 0.248**). The comparison still favored correct inputs when restricted to 118 paired attempts with the requested ion present in both outputs (**ρ = 0.592** and **0.369**, respectively). Within-ion examples for correct Prefix include **ρ = 0.426 for Al** and **0.632 for Y**. These are descriptive results across repeated target groups.

**Interpretation.** The model shows evidence of steering theoretical capacity, especially in ranking. Exact targeting was limited, and the absolute tolerance hit count was tied with shuffled Prefix. The no-formula benchmark deliberately included unusual targets. Its median requested capacity was **222.29 mAh/g** versus **70.27 mAh/g** in training, and its maximum request was **2,380.79 mAh/g**. The shuffled control drew ordinary training triples and changed all three values together, so the comparison leaves open how much of the response is specific to the capacity input alone. [Capacity scoring code](CrystaLLM-pi-Cathode-GPU/HPC/capacity_check.py) · [Capacity summary](crystallm_mattersim_results/results/capacity_summary.csv) · [Capacity by working ion](crystallm_mattersim_results/results/capacity_by_ion.csv)

### Discharged-state hull energy remains unresolved

In the property-only outputs with MatterSim scores, the Spearman correlations between generated hull energy and the original requested value were **0.002** for Base, **−0.006** for Domain, **−0.024** for correct Prefix, and **0.035** for shuffled Prefix. Shuffled Prefix had **ρ = 0.017** against the hull value actually fed. The available score therefore shows little systematic response to the hull target.

There was also a calibration issue. On the **32 real property-only target materials**, MatterSim hull energies had **ρ ≈ −0.05** against the published Energy-GNoME labels. Across **90 scored real targets** from both modes, **ρ ≈ 0.005**. The median MatterSim value was **−0.0053 eV/atom**, compared with **0.0140 eV/atom** for the Energy-GNoME label. MatterSim can supply candidate rankings under its own reference, while the weak agreement limits what this comparison says about hitting an Energy-GNoME hull target. [Hull comparison code](CrystaLLM-pi-Cathode-GPU/HPC/ehull_check.py) · [Merged hull data](crystallm_mattersim_results/results/ehull_merged.csv)

### Capacity and hull hits without requiring the target ion

Because the property-only prompt supplied three numbers, this follow-up check allowed **any supported working ion in the generated CIF**. For each structurally valid CIF, I calculated theoretical capacity separately for each supported ion present, using the same full-extraction convention as the original capacity check. I counted a capacity hit if any estimate was within **±20 mAh/g** of the request. I counted a hull hit if the saved MatterSim score was within **±0.025 eV/atom** of the request. Each row uses all **960 attempts** as the denominator.

| Model | Capacity hit | Hull hit | Both in the same CIF |
|---|---:|---:|---:|
| Original base | 56 | 59 | 0 |
| Cathode fine-tune without property inputs | 90 | 93 | 6 |
| Prefix with correct inputs | 100 | 79 | **24** |
| Prefix with shuffled inputs | 108 | 97 | 15 |

Correct Prefix had the most joint hits, with **24/960 (2.5%)**, compared with **15/960 (1.6%)** for shuffled Prefix and **6/960 (0.6%)** for Domain. Shuffled Prefix recorded more hits on each property individually. Allowing the best-fitting ion after generation makes this a permissive estimate. The table checks two properties, and the generated voltage remains unmeasured. [Saved property-only CIFs and target records](CrystaLLM-pi-Cathode-GPU/cathode_finetune/evaluation_energy_gnome/property-only/) · [Capacity calculation](CrystaLLM-pi-Cathode-GPU/HPC/capacity_check.py) · [MatterSim scores](crystallm_mattersim_results/results/sun_crystallm.csv)

### Voltage and three-property accuracy remain unmeasured

The saved results have requested voltages and the values supplied to the Prefix model. There are no independent generated-structure voltage scores in the supplied run. The evaluation planned to measure the fraction within **0.25 V**, **20 mAh/g**, and **0.025 eV/atom** simultaneously. The corresponding per-candidate score files were still pending in the completed job log. The discovery example yielded **64 structurally valid CIFs with a supported ion present**, **59 MatterSim scores**, **40** outputs at or below the screening cutoff, and **30** exported strict S.U.N. flags. This is a demonstration of candidate generation and screening at one requested triple. [Scoring protocol](CrystaLLM-pi-Cathode-GPU/cathode_finetune/EXPERIMENT_PROCESS.md) · [Discovery summary](CrystaLLM-pi-Cathode-GPU/cathode_finetune/discovery/targets_energy_gnome/summary.json) · [GPU evaluation log](CrystaLLM-pi-Cathode-GPU/HPC/logs/cllm-eval-131991.out)

## 9. Saved weights and local use

All six runs have a `final/model.safetensors` file under [runs_energy_gnome](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/). Each run also includes the tokenizer files, model configuration, run specification, dataset manifest, validation score, and training environment record. **Keep the run directory together**, especially for Prefix, which uses the saved `scaler.json` to interpret physical inputs.

| Use | Local weights | Size per weight file |
|---|---|---:|
| Formula-guided CIF generation | [Domain 42](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/domain_42/), [Domain 43](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/domain_43/), [Domain 44](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/domain_44/) | About 99 MiB |
| Generation with numerical properties | [Prefix 42](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/prefix_42/), [Prefix 43](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/prefix_43/), [Prefix 44](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/prefix_44/) | About 148 MiB |

**Local CPU verification.** Domain 42 generated three complete, strictly valid CIFs for the bracketed formula `K8Al4Ni4F28`. One was independently checked against its reference with `StructureMatcher` and matched. Prefix 42 generated five attempts at the original discovery triple and produced three valid CIFs containing at least one supported ion. These small runs took about **11 seconds for Domain** and **22 seconds for Prefix**, including model load and structural checks. The test used a temporary tokenizer compatibility shim with the Mac’s Transformers 5 installation and the checkpoint vocabulary. The GPU run recorded Transformers **4.57.6**. Small inference batches are practical on the Mac. GPU or cluster resources help with retraining, large generation batches, and relaxation campaigns. [GPU environment record](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/prefix_42/environment.txt)

## 10. Conclusion

**We built and verified a cathode-adapted CrystaLLM-π system.** Its clearest result is **formula-guided recovery**, where the Domain model improved strict validity from **34.3% to 69.4%** and raised 10-attempt recovery from **10 to 42–43 of 64** held-out targets. That supports using the existing checkpoint and results for a project about adapting a crystal language model to cathode candidates. Domain is the strongest variant tested for that task, within the seven working-ion groups sampled. “Best” here describes the tested configurations and benchmark.

The **Prefix model supports property-conditioned generation** and offers evidence that numerical inputs influence which structures it writes, particularly through **theoretical-capacity ranking and working-ion presence**. Exact capacity targeting remained limited, the hull comparisons were inconclusive, and the experiment leaves voltage and joint property accuracy open. The screened outputs are candidates for further study. A demonstrated cathode also needs evidence about its charge and discharge states and electrochemical behavior.

Further work depends on what claim the project needs:

| Claim to extend | Smallest useful follow-up |
|---|---|
| Formula recovery for Li or Na | Evaluate the **saved checkpoints** on existing Li- and Na-labeled test rows. Use a fixed number per ion and nonoverlapping sampling streams. |
| A single property causes a measurable change | Hold two property values and the chemistry fixed. Sweep the third within a well-represented range and compare changes per target against the shuffled control. |
| Generated candidates hit all three targets | Independently score charged and discharged endpoints with a consistent energy reference. Report coverage, errors, and joint hits per total attempt. |
| A stronger Prefix checkpoint with the same data | Run a controlled comparison with an explicit working-ion input using the existing labels and evaluate it on the same split. This is a follow-up hypothesis. |

## Appendix A. Per-seed structural counts

Every formula row below has **640** attempts and **64** targets. Every no-formula row has **320** attempts. “Valid with target ion” requires a strictly valid compound containing the working-ion label associated with the target. [Structural summary](crystallm_mattersim_results/results/structural_summary.json) · [Capacity summary](crystallm_mattersim_results/results/capacity_summary.csv)

| Setting | Seed | Formula parsed | Formula valid | Composition matched | Structure matched | Targets recovered at 10 | No-formula parsed | No-formula valid | Valid with target ion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 42 | 536 | 221 | 463 | 68 | 10 | 319 | 314 | 20 |
| Base | 43 | 540 | 219 | 466 | 67 | 10 | 319 | 314 | 21 |
| Base | 44 | 542 | 219 | 468 | 66 | 10 | 319 | 314 | 21 |
| Domain | 42 | 614 | 446 | 582 | 326 | 42 | 301 | 200 | 37 |
| Domain | 43 | 624 | 447 | 588 | 328 | 43 | 304 | 206 | 35 |
| Domain | 44 | 621 | 439 | 589 | 326 | 43 | 303 | 211 | 35 |
| Prefix, correct | 42 | 625 | 438 | 590 | 322 | 42 | 296 | 197 | 112 |
| Prefix, correct | 43 | 620 | 428 | 582 | 314 | 42 | 304 | 181 | 96 |
| Prefix, correct | 44 | 625 | 420 | 587 | 308 | 41 | 296 | 193 | 101 |
| Prefix, shuffled | 42 | 628 | 429 | 590 | 316 | 42 | 308 | 224 | 75 |
| Prefix, shuffled | 43 | 621 | 424 | 585 | 311 | 42 | 305 | 195 | 76 |
| Prefix, shuffled | 44 | 621 | 425 | 583 | 304 | 41 | 299 | 200 | 89 |

## Appendix B. Exact benchmark inputs

### Formula prompts

Each listed formula was inserted into `data_[…]` after the start-of-sequence token. Groups use the dataset’s working-ion label. [Raw generation records](CrystaLLM-pi-Cathode-GPU/cathode_finetune/evaluation_energy_gnome/formula/domain_42/generations.json)

| Working ion | Formula strings |
|---|---|
| Al (20) | `K8Al4Ni4F28`, `Pr24Al8Au40`, `Y2Ho22Al2Co8Sn2`, `Sc36Al2Re14Se4`, `Dy4Lu28Al8Pt8`, `Tb14Y18Al8Ni8`, `Y32Al8Pd4Pt4`, `Ho10Al1Sn1Bi4`, `Yb2Er2Al1Os7`, `Lu20Al2Pb10S4`, `Tm4Al1Tc1Ru6`, `Y32Al8Ru4Pt4`, `Cs12Al2Te8Br2`, `Ce6Al4In2Ru4`, `Pr4Al4Ir3Pt1`, `Er48Al12Pd9Ru3`, `Tb4Al2Ir2Ru2`, `Ce4Nd2Al4In2Ru4`, `Lu18Th14Al8Co8`, `Tb3Pr1Al4Ru4` |
| Ca (4) | `Ca1Tb5Dy1Ir1Br12`, `Ca3Tb18Ir3Br36`, `Ca4Sc4Pt8O28`, `Ca1Ta8Co1S16` |
| Cs (10) | `Cs4Tb10Dy2Te20`, `Cs3Pr3Ta18Br54`, `Cs16Na8Dy2Y6Sb16`, `Cs6Tm1Lu1Br12`, `Cs4Mg2Ti2Zn4As8`, `Cs4Rb8Zn4O10`, `Cs4Ga4Si4O16`, `Cs4Hf2Zn6Sb8`, `Cs2Tb1Sm1Sb4Au4`, `Cs4Cr4P16O48` |
| K (6) | `K8Ca2V6F28`, `K1Sc1Si2Au2`, `K4Li4Ho4P24Pd80`, `K4Tm8Cu4S16`, `K32Sc24Si4Br80`, `K8Ca4Mo4F28` |
| Mg (1) | `Tm1Mg1Ta8S16` |
| Rb (14) | `Rb1La1Cr2O8`, `Rb4Gd2Dy10F40`, `Rb3Sn12Se24`, `Rb4In8Au12`, `Rb4Ir2S12O42`, `K1Rb3U2Br12`, `Cs12Rb1Zr2In6As10`, `Rb6Tb1Rh1F12`, `Rb8Ta12Br28O20`, `Rb32Y24Si4I80`, `Rb4Hf6C1I18`, `Rb6Sr3Nb18Br54`, `Rb4Hf1Zr7Se16`, `Rb12Ti8Al4O28` |
| Y (9) | `La1Y6Mn1I12`, `Y16Sb2Pd44Pt4`, `Y2Er10Ru4O28`, `Y18Er2Bi4Pb12`, `Yb2Y6Pt4Rh4O28`, `Y2Re6O24`, `Pr1Y4Th3S12`, `Y4Th2P12Rh18`, `Tb2Y3Ta1Ru1O12` |

### Property-only targets

Values are rounded here for readability. The saved records preserve full-precision requested and normalized input values. The shuffled records also store the actual vector fed to each run. [Correct inputs](CrystaLLM-pi-Cathode-GPU/cathode_finetune/evaluation_energy_gnome/property-only/prefix_42_right/generations.json) · [Shuffled inputs](CrystaLLM-pi-Cathode-GPU/cathode_finetune/evaluation_energy_gnome/property-only/prefix_42_shuffled/generations.json)

| Candidate ID | Voltage (V) | Capacity (mAh/g) | Hull energy (eV/atom) |
|---|---:|---:|---:|
| Al:0bf6f29068 | 1.84278 | 700.02815 | 0.05845 |
| Al:21d42b18ff | 0.08640 | 410.00263 | 0.00359 |
| Al:40798c7925 | 0.08852 | 34.99529 | 0.24052 |
| Al:4128e92273 | 1.26097 | 285.36336 | 0.06242 |
| Al:4d4f898c70 | 1.02816 | 875.91982 | 0.00414 |
| Al:683193186e | 0.81679 | 1,073.21373 | 0.09380 |
| Al:c752c1f33a | 0.39757 | 656.96557 | 0.01005 |
| Al:cd823cc36a | 0.47947 | 2,380.79219 | 0.01275 |
| Al:e21b44bd22 | 2.93094 | 867.97832 | 0.06391 |
| Al:f5f0003a34 | 2.30652 | 391.09210 | 0.03462 |
| Ca:468a97a5a9 | 1.91618 | 68.88302 | 0.47160 |
| Ca:591497b606 | 3.33034 | 293.70974 | 0.00000 |
| Ca:8543a00909 | 3.95786 | 485.63234 | 0.00511 |
| Ca:bb459ec085 | 4.59879 | 257.49699 | 0.05167 |
| Ca:c47ab067fc | 2.78638 | 178.43132 | 0.24735 |
| Cs:3a49834b4b | 1.97563 | 10.75877 | 0.00003 |
| Cs:8199988a42 | 6.85838 | 61.03182 | 0.00225 |
| Cs:821279dc66 | 2.87676 | 49.66764 | 0.00038 |
| Cs:d817b072ff | 5.36210 | 43.20753 | 0.00646 |
| K:166b13e5f4 | 4.62933 | 42.11988 | 0.07454 |
| K:c844cefcfe | 0.55348 | 68.36076 | 0.01251 |
| Li:d9b1deaafe | 2.92883 | 578.20630 | 0.02910 |
| Mg:f6ba77151f | 1.26291 | 41.77343 | 0.10640 |
| Na:69c11ea48f | 3.73581 | 40.63481 | 0.05126 |
| Y:57d6135a21 | 0.20019 | 148.11743 | 0.49217 |
| Y:a8740a0e1f | 0.56806 | 305.87740 | 0.27414 |
| Y:a93e43fdd8 | 0.90888 | 26.73709 | 0.33547 |
| Y:ab68015244 | 0.58999 | 545.33822 | 0.76840 |
| Y:d1ebdf39df | 2.01766 | 187.08344 | 0.20163 |
| Y:db98e5b5ed | 0.11847 | 175.22811 | 1.05281 |
| Y:efe161e416 | 0.80567 | 558.19757 | 0.27301 |
| Y:f7083dfa27 | 0.04054 | 44.35635 | 2.89041 |
