# Cathode Material Generation: Full Project Context and Progress Report

**Project:** BattGPT / Knowledge-Driven Representation and Analysis of Battery Cathode Materials for Accelerated Discovery  

This report covers the wider project. Paths shown as code refer to historical artifacts in the original workspace. The standalone fine-tuning experiment and its saved outputs are indexed in the [CathodeLLM README](README.md).
**Report date:** 31 October 2026, India time  
**Scope:** Work recoverable from this project workspace, saved experiment artifacts, the phase presentation, and local Git history.  
**Terminology:** The project owner confirmed that **k-Ont means our extension of OnT to the populated knowledge graph, including ABox instances, relations, and a numerical feature channel**.

**Navigation:** [Overall position](#1-overall-position) · [Ontology and KG](#4-knowledge-representation-ontology-and-populated-kg) · [HGT experiments](#5-first-kg-conditioning-route-hgt-into-crystallm) · [k-Ont](#7-k-ont-extending-ont-to-material-instances-and-kg-relations) · [Cathode adapter](#8-cathode-specific-ont-to-crystallm-pipeline) · [Direct injection](#9-direct-ont-injection-the-three-placements-we-tested) · [583-structure results](#10-larger-direct-injection-evaluation-583-structures) · [Learned prefix](#11-learned-ont-prefix-addressing-the-raw-injection-mismatch) · [MatterGen and shortlist](#12-downstream-mattergen-screening-and-candidate-selection) · [Current status](#14-current-status-by-component) · [Next work](#15-next-work-needed-to-turn-progress-into-a-defensible-result) · [Sources](#17-source-map-and-reproducibility-references) · [Complete shortlist](#appendix-a-complete-saved-29-configuration-shortlist).

## 1. Overall position

We have built and investigated the main pieces of a knowledge-conditioned cathode discovery system: a battery ontology, a populated materials knowledge graph, graph and ontology encoders, several ways to inject their representations into CrystaLLM, generation and validation code, and a downstream candidate-screening track.

The strongest established progress is:

1. **A substantial knowledge representation foundation.** Saved reports describe a 5,000-material Materials Project KG with 8,365,553 RDF triples, crystal structures, numerical properties, battery roles, and traceable graph tensors.
2. **Working knowledge-to-generator connections.** HGT embeddings and OnT concept vectors have both been connected to CrystaLLM. Injection changes outputs, but its usefulness depends strongly on the placement and training scheme.
3. **A clear comparison of direct OnT injection methods.** On the saved 10-seed experiment, the project validator accepts vanilla, residual injection, and K/V injection at 10/10 each, versus 3/10 for token insertion. These results were rechecked for this report.
4. **A larger saved generation evaluation.** The evaluation archive contains 59 JSON files and 583 evaluated structures. Among 19 target labels shared by all modes, novel entries with nonnegative reported energy above hull at most 0.10 eV/atom number **8 for vanilla, 9 for needed-concept K/V, and 14 for the broader K/V pool**. Composition retention remains poor, so this does not establish an ontology-driven cathode discovery advantage.
5. **Small-scale k-Ont evidence.** We extended OnT beyond class concepts to material-instance verbalizations, type assertions, and KG relations. Saved notes report strong typing and material-to-crystal retrieval at 25-material scale, alongside weak parent/sibling clustering and a hardware barrier to full-scale training.
6. **A learned-prefix implementation and smoke tests.** We implemented a trainable way to map OnT vectors into CrystaLLM's own attention coordinates. It learns under teacher forcing, but the short saved run does not generate the requested families reliably.
7. **A downstream materials shortlist.** The presentation reports oxidation-state-conditioned MatterGen generation, screening, DFT assessment, and synthesis/XRD of Li3Mn2NiO6. A local CSV preserves 29 candidate configurations across 20 formulas and includes the selected material's theoretical capacity, voltage, and reported energy above hull. The raw DFT and experimental records are not in this workspace.

**The central open research question is still whether ontology knowledge gives reliable, reproducible improvements in requested composition, structure family, and usable cathode candidates over matched vanilla, wrong-concept, and random-vector controls.** We have demonstrated infrastructure and several useful effects; we have not yet closed that causal comparison.

### How to read the evidence

This report distinguishes four levels of support:

| Evidence level | Meaning |
|---|---|
| **Rechecked artifact** | A saved result, table, tensor, or CIF was inspected or recomputed while preparing this report. |
| **Recorded experiment** | A project study or implementation log reports the result; the complete original run artifacts may be absent. |
| **Presentation-reported** | A result appears in the phase presentation, with only partial or no supporting raw artifacts locally. |
| **Implemented / planned** | Code or a design exists; this alone does not show that a successful training or evaluation run occurred. |

The report is comprehensive for the available local evidence. It cannot reconstruct unsaved conversations, remote runs, or missing files. No model training, generation campaign, DFT calculation, or synthesis was rerun for this review.

## 2. What the project is trying to achieve

The intended scientific workflow is to represent battery knowledge explicitly, convert it into a usable conditioning signal, guide crystal or formula generation, and then screen the resulting candidates for chemistry, stability, and battery relevance.

```text
EMMO / BattINFO / BattGPT schema + Materials Project facts
                         |
             +-----------+-----------------+
             |                             |
        TBox: classes                 ABox: instances
       and logical axioms         materials, crystals, values
             |                             |
       OnT class encoder           HGT, or our k-Ont extension
             |                             |
             +-----------+-----------------+
                         |
        Knowledge vectors / memory bank / learned bridge
                         |
                  Frozen CrystaLLM
                         |
              Candidate CIFs and formulas
                         |
         Composition / structure / novelty / stability checks
                         |
       Planned merged handoff to oxidation-state-conditioned MatterGen
                         |
             MLFF screening -> DFT -> experiment
```

The lower MatterGen/DFT track has its own reported results. A fully traced handoff from a particular ontology-conditioned CrystaLLM output into that track has not been demonstrated by the available artifacts.

### Important distinctions

- **Ontology / TBox:** Defines concepts such as `StructureFamily`, `SpinelStructure`, and battery roles, together with their hierarchy and relations.
- **Knowledge graph / ABox:** Contains particular materials, their crystals, elements, properties, and relation assertions.
- **OnT:** The upstream ontology encoder used for class-level concepts and axioms. Its published method combines language representations with hyperbolic modeling of Description Logic EL. [OnT paper](https://arxiv.org/abs/2507.14334).
- **k-Ont:** Our project extension of that encoder to instance-level KG information. It is separate from simply injecting a TBox class vector.
- **CrystaLLM:** An autoregressive model of CIF text; its generated output can already contain a full crystal structure. In the team's broader workflow, formulas extracted from such output are also intended to seed a separate structure-generation track. [CrystaLLM paper](https://www.nature.com/articles/s41467-024-54639-7).
- **MatterGen:** A diffusion-based inorganic crystal generator with adapter-based conditioning. The project's oxidation-state adaptation is a downstream team track, distinct from our CrystaLLM injection experiments. [MatterGen paper](https://www.nature.com/articles/s41586-025-08628-5).

## 3. How the work developed

Dates below come from document contents, the dataset manifest, Git commits, or saved artifact metadata. They indicate evidence available for a stage, rather than a complete day-by-day execution history.

| Stage / period | Main work | Outcome |
|---|---|---|
| KG foundation; manifest dated 5 August 2026 | Battery schema, MP material population, RDF exports, graph tensors, validation and reconstruction reports | A documented 5,000-material KG and traceability design. |
| August to 1 September study | HGT training, embedding export, composition lookup, CrystaLLM cross-attention fine-tuning | Some chemistry retention improved; syntax and free-running generation frequently deteriorated. |
| September encoder investigation | Survey of KG encoders and alternatives to HGT; exploration of OnT for KG instances | Identified the TBox/ABox gap and designed the k-Ont extension. |
| September k-Ont work; explicit 23 September updates | Streaming extraction, real TBox recovery, ABox verbalization, merged training rows, typing and relation checks | Small-scale learning demonstrated; full-scale run and final generator wiring remained unfinished. |
| Later cathode pipeline work | Modular ontology imports, grounding, family memory banks, hyperbolic bridge, gated adapters, family validation | Code and a 10-candidate saved report exist; several limitations prevent treating it as a successful cathode-generation benchmark. |
| Direct-injection summary saved in early October | Token, residual, and K/V placements; 17 needed concepts versus a capped broader pool | K/V retained syntax while changing some outputs; semantic steering remained unproven. |
| Prefix artifacts dated 15 October | MP20/MPTS52 labeling, OnT class-vector export, learned-prefix smoke runs and evaluation | Prefix learning worked on a small subset; free-running generation and family accuracy were poor. |
| Candidate CSV / phase presentation | Oxidation-state MatterGen track, candidate screening, Li3Mn2NiO6 selection | 29 candidate configurations preserved; downstream scientific claims reported in slides. |
| Archive and analysis available by late October | 583-structure evaluation and extraction of actual compositions, novelty flags, and reported hull energies | More informative comparison than the original 10-CIF test, with substantial composition drift and provenance gaps. |

The phase presentation has an internal date of 15 September 2026, while the local file was saved later. Its status labels are therefore treated as a presentation snapshot, not as the definitive latest state of every code branch.

## 4. Knowledge representation: ontology and populated KG

### 4.1 What we represented

The project uses EMMO/BattINFO-related domain ontologies for established physical and battery concepts, and adds local vocabulary for crystallography and structural-family conditioning.

The local schema covers:

- Crystal structures, unit cells, lattice parameters, atomic sites, species, and elements.
- Space groups, crystal systems, coordination geometry, and crystal bonds.
- DFT-related quantities such as band gap, formation energy, energy above hull, bulk modulus, and shear modulus.
- Battery roles and cell-level electrochemical quantities.
- A structure-family taxonomy used as the vocabulary for conditioning generation.

The local TTL records additional schema work: `hasBondTo` derived through a bond/target-site property chain; explicit site/species and unit-cell/site restrictions; pressure-based anchoring of modulus properties; and reuse of electrochemical domain classes.

### 4.2 Structure-family vocabulary

The checked-in grounding artifact and prefix code use these nine leaves:

```text
StructureFamily
├── OxideStructureFamily
│   ├── LayeredOxideStructure
│   ├── SpinelStructure
│   └── RockSaltStructure
├── PolyanionStructureFamily
│   ├── OlivineStructure
│   └── NASICONStructure
├── SulfideStructureFamily
│   ├── LGPSTypeStructure
│   └── ArgyroditeStructure
├── GarnetStructure
└── PerovskiteStructure
```

This is a battery-material vocabulary wider than cathodes alone. In particular, several sulfide and garnet examples concern electrolytes. A structure-family label by itself does not establish a cathode role.

### 4.3 Populated KG scale

The following values agree across the saved statistics, metadata, and dataset manifest. They were checked for consistency, but the large source graph and tensor files are absent from the current `output/` directory, so the complete graph audit was not rerun.

| Quantity | Recorded value |
|---|---:|
| Materials | 5,000 |
| Crystals | 5,000 |
| Unit cells | 5,000 |
| Atomic sites | 156,630 |
| Crystal connectivity bonds | 596,434 |
| RDF triples | 8,365,553 |
| Elements / atomic species | 83 / 83 |
| Space groups / crystal systems | 155 / 7 |
| Property nodes | 35,565 |
| Battery-role individuals | 4 |
| Heterogeneous node / edge types | 10 / 11 |

Battery-role distribution is recorded as:

| Role | Materials | Share |
|---|---:|---:|
| Positive electrode | 3,294 | 65.88% |
| Negative electrode | 289 | 5.78% |
| Electrolyte | 42 | 0.84% |
| Separator | 1 | 0.02% |
| Generic / unclassified | 1,374 | 27.48% |

Thus 3,626/5,000 materials have one of the four explicit roles. This is the coverage used by the later k-Ont electrode-role channel. The distribution is a recorded KG assignment; it is not experimental verification of each material's battery function.

The tensor design includes numerical features rather than only node IDs: Material `[5000, 11]`, UnitCell `[5000, 6]`, AtomicSite `[156630, 4]`, AtomicSpecies `[83, 5]`, Element `[83, 7]`, and Property `[35565, 1]`, along with the remaining node types. Bond edges have a distance attribute.

### 4.4 Validation and traceability progress

Saved reports record:

- A graph-validation pass with zero reported errors or warnings.
- URI mappings from graph tensors back to RDF entities.
- Explicit reified bond URIs for connectivity edges.
- A reconstruction pass reporting full recovery of exported topology.
- A final Stage 2.3.2 audit with 7/7 recorded checks passing.
- Dataset versions, export checksums, ontology mappings, relation mappings, and feature descriptions.

These are useful engineering deliverables. The saved reports' statements about provenance, OWL compliance, and validation remain historical audit claims unless the underlying artifacts and checks are rerun.

### 4.5 Ontology versions must be kept separate

There are at least three snapshots in the evidence:

| Snapshot | Evidence |
|---|---|
| KG-generation schema | Dataset manifest: ontology 0.2.2; saved audit reports 12 local classes, 21 object properties, 31 datatype properties. |
| Checked-in standalone schema | Both local `battgpt_v0.3.0.ttl` copies declare version 0.3.0. Fresh RDF parsing gives **730 triples, 32 classes, 28 object properties, 30 datatype properties**, without importing their closure. |
| Presentation snapshot | Slides report version 0.3.2, 894 triples, the same 32/28/30 class/property counts, all nine family leaves disjoint, and ELK/HermiT checks. |

The v0.3.2 counts and reasoner results are presentation-reported. The exact 894-triple schema and reasoner logs were not found locally. The standalone schema, imported closure, and populated KG also have different scopes, so their triple counts should never be compared as though they were the same artifact.

**Sources:** KG statistics (`output/statistics_report.md`), dataset manifest (`output/dataset_manifest.json`), validation (`output/validation_report.md`), reconstruction (`output/reconstruction_report.md`), final audit (`output/final_stage23_verification.md`), standalone ontology (`batt-updated/battgpt_v0.3.0.ttl`), and the phase presentation, slides 5–11.

## 5. First KG-conditioning route: HGT into CrystaLLM

### 5.1 What we implemented

The first instance-aware route was:

```text
Battery KG -> heterogeneous graph features -> HGT link-prediction training
          -> frozen 32-dimensional node embeddings
          -> lookup by material formula and constituent elements
          -> learned projection + cross-attention in CrystaLLM
```

For a formula such as LiFePO4, the lookup stacks a material vector and vectors for Li, Fe, P, and O. This gives multiple memory slots, rather than a natural-language KG paragraph.

The design avoided free-form KG text because the CrystaLLM tokenizer has a small CIF-oriented vocabulary; arbitrary ontology prose would map poorly into that vocabulary.

The recorded HGT model used one layer, two heads, 32-dimensional output embeddings, and 30 training epochs. Its preserved training summary records 54,287 training edges and 6,785 in-vocabulary validation edges. The HGT export metadata has **nine node types and no `AtomicSite` type**, whereas the original Stage 3 graph specification has ten. Therefore this trained export should not be described as a complete learned encoding of every atomic-site and bond detail in the original graph.

### 5.2 HGT results

The working HGT directory is currently marked deleted, but its logs and metadata remain readable in Git commit `77b4a7c`.

| Epoch | Training loss | Validation MRR | Hits@1 | Hits@10 |
|---|---:|---:|---:|---:|
| 1 | 0.822607 | 0.048004 | 0.018 | 0.110 |
| 10 | 0.689646 | 0.053695 | 0.020 | 0.116 |
| 30 | 0.635186 | **0.065771** | **0.031** | **0.130** |

Learning occurred, but ranking remained weak. An older integration note quotes a best MRR around 0.11; the preserved training summary and CSV support **0.065771**, which is the value used here.

### 5.3 What happened when injected into CrystaLLM

The principal August run froze the small CrystaLLM backbone and trained roughly 8.4 million bridge/cross-attention parameters across all eight blocks. The recorded recipe used approximately 1,000 CIFs, 2,000 steps, learning rate 1e-4, batch size 1, block length 512, and Apple MPS.

| Test from the study log | Vanilla | August HGT-conditioned model | Interpretation |
|---|---|---|---|
| LiFePO4 prompt, 3 samples | 0/3 parse; 0/3 include all Li/Fe/P/O in site rows | 1/3 parse; 3/3 include all four elements | Useful chemistry bias in this small case, with grammar problems. |
| Li3Mn2NiO6 full-header prompt, 3 samples | 2/3 parse; average 8.3 site rows | 1/3 parse; average 1.7 site rows | Conditioning damaged site-row generation relative to vanilla. |

These are small prompt-specific observations, not general performance estimates.

### 5.4 Other variants we tried

| Variant | Recorded outcome |
|---|---|
| KG facts as prompt text | Rejected before implementation because of tokenizer mismatch. |
| Ungated cross-attention in all eight layers | Produced the useful chemistry effect above, but hurt occupancy/site-row syntax. |
| Zero-initialized gated attention in the final two layers | Aborted; sampled site rows collapsed. One saved checkpoint was iteration zero, so it was not a successful trained variant. |
| Final-four-layer gated architecture loaded from the August checkpoint | Checkpoint and architecture mismatched; earlier attention weights were dropped and new zero gates disabled conditioning. This was not a fair retest of the August model. |
| Same August architecture with occupancy normalization and 30% KG dropout | Iteration 1,000 generated eight site rows and was saved; iteration 2,000 reached lower validation loss but generated zero site rows. |
| HGT soft-prefix idea | Discussed in the study; no HGT-prefix checkpoint recorded there. The later `ont_prefix/` implementation uses OnT vectors instead. |
| Vanilla generation plus element filtering | A fallback screening route exists in `sample_with_kg.py`; this is post-generation filtering, not proof of in-model knowledge use. |

**What we learned:** a correct lookup and falling next-token loss do not guarantee good autoregressive CIF generation. Injection strength, model coordinate alignment, layer placement, and training distribution all matter. Improving the graph encoder alone would not necessarily fix the syntax failure.

**Sources:** HGT experiment study (`HGT_CRYSTALLM_EXPERIMENT_STUDY.md`), integration specification (`HGT_CRYSTALLM_INTEGRATION.md`), KG lookup code (`CrystaLLM/crystallm/kg_context.py`), and Git-preserved HGT logs listed in Section 17.

## 6. Encoder research and the decision to extend OnT

The project compared several families of representation methods in KG_ENCODER_SURVEY.md (`KG_ENCODER_SURVEY.md`) and in the phase presentation:

| Method family | Why we considered it | Project status / lesson |
|---|---|---|
| HGT | Typed nodes, heterogeneous relations, numerical node features | Implemented and trained; weak link ranking and difficult CIF conditioning. |
| OnT | Language-aware ontology concepts, hierarchy, and logical-role modeling | Implemented for TBox; needed an explicit ABox extension for material-specific knowledge. |
| KEPLER / SimKGC / LMKE / KG-BERT | Language-model representations of entity descriptions and triples | Researched alternatives; no local completed training results found. Material descriptions would need structured verbalization. |
| RotatE / HousE | Multi-relational KG embeddings | Considered as non-language-model alternatives; no completed local experiment found. |
| RulE | Rules and relations in an embedding model | Surveyed; did not match the project's available rule structure closely enough to become the implemented route. |
| BoxEL / Box2EL and related geometric methods | Explicit treatment of class regions and individuals | Discussed for TBox/ABox modeling; no local completed cathode-generation experiment found. |
| KG-Adapter | Knowledge injection into a frozen language model | Useful related architecture, but not an encoder replacement and not directly transferable to a small CIF vocabulary. |
| HCOE and statistical-EL embedding papers | Additional ontology/hyperbolic/probabilistic representation literature saved as PDFs | Supporting research material; no local battery experiment using these methods was found. |

The earlier survey favored HGT for the available typed graph. The later k-Ont design pursued a different objective: retaining OnT's language/hierarchy machinery while adding instance and numeric information. These are successive research choices, not evidence that all surveyed approaches were implemented.

## 7. k-Ont: extending OnT to material instances and KG relations

### 7.1 The problem we identified

Standard OnT preparation primarily walks ontology classes and properties. A class embedding such as `substance` cannot distinguish LiMgP from LiZnP, or two materials with different band gaps and stability. Passing the whole populated KG into the normal class-oriented loader would not automatically solve this.

Our extension therefore keeps the same language encoder and hyperbolic representation machinery, but supplies explicit instance information as training examples.

```text
Large populated KG
   -> streaming extraction of materials and related entities
   -> structured instance verbalizations V(a)
   -> real TBox rows + ABox type rows + ABox relation rows
   -> OnT training and standalone instance evaluation
   -> proposed export z(a) = [v(a); scaled numerical features]
   -> proposed formula lookup into CrystaLLM's knowledge pathway
```

### 7.2 What we built

| Component | Implementation / progress |
|---|---|
| Streaming ABox extraction | `extract_abox.py`; avoids loading millions of triples through the ontology training stack. Full 5,000-material extraction is recorded as verified in about 71 seconds. |
| Instance verbalization | `verbalize_abox.py`; deterministic material descriptions with chemistry, structure/property information, and a battery-role line where present. |
| Real TBox recovery | `extract_tbox.py`; scans the entire large TTL because declarations occur throughout the file, not only at its beginning. |
| Small training schema | Local declarations plus stub declarations for externally referenced types; avoids importing the entire EMMO closure into this experiment. |
| Training-row merge | `merge_abox.py`; mixes TBox hierarchy rows, instance typing, and existential-style relation rows. |
| Configurable training driver | `train_abox.py`; material count, epochs, and batch settings can vary; device selection supports CUDA, MPS, and CPU. |
| Standalone checks | Material type accuracy, material-to-crystal retrieval, electrode-role accuracy, and embedding crowding measurements. |

The real-TBox extraction is recorded as recovering **12 local classes, nine external-type stubs, 21 object properties, 31 datatype properties, and ten local subclass axioms** from the older populated KG snapshot. This is different from the later standalone structure-family ontology.

### 7.3 The training signals

We reused OnT's hierarchy and existential-relation losses through these channels:

| Knowledge assertion | Training interpretation |
|---|---|
| Class subsumption | Preserve class-to-parent hierarchy. |
| A material has type Substance | Place its verbalization relative to the true type, with negatives. |
| `hasStructure(material, crystal)` | Relate the material representation to its crystal verbalization using an existential-style row. |
| `belongsToElectrode(material, role)` | Relate the material to one of four battery-role fillers; available for 3,626 of 5,000 materials in the recorded KG. |

This reuse is an empirical modeling choice. Treating an instance type assertion like a hierarchy example does not make the representation a proven logical model of all ABox semantics. The project plan explicitly calls for validation and a type-loss ablation.

The electrode-role channel was added because it ties material instances into the deeper battery-role hierarchy, rather than only placing every material under a broad `substance` class. The driver implements a 25% random baseline for its four role fillers; no final quantitative electrode-role result was found in the saved result files reviewed here.

### 7.4 Critical bugs and hierarchy fixes

The work uncovered several concrete issues:

1. **Schema extraction from only the file head was incomplete.** Class and property declarations are scattered across the large TTL. The extractor was changed to scan the entire source.
2. **The original negative sampler could sample the true child or parent as a negative.** With a 21-concept pool and ten negatives, contamination was severe: the project notes record nine of ten axioms affected. `_safe_sample` excludes the relevant true concepts; regenerated data was recorded as having zero contaminated axioms.
3. **Weak TBox clustering persisted after the sampler correction.** The latest local commit adds fresh negatives per oversampled example and raises TBox sampling/loss emphasis. That code change is preserved in Git, but no newer complete result table establishing that clustering was solved was found.
4. **A second ABox relation was added.** `belongsToElectrode` supplements `hasStructure`, providing a direct battery-role signal.

Git commits on 23 September preserve these changes: `8aab8bf` (real TBox extraction), `dd07e06` (electrode relation and negative-sampling fix), and `77b4a7c` (fresh negatives and higher TBox emphasis).

### 7.5 Saved small-scale results

There are multiple experiments; their denominators and concept pools must remain separate.

| Experiment | Evidence | Result |
|---|---|---|
| One material: LiMgP | Saved `sit_below_check.json`; 20 steps, MiniLM-L12-v2, MPS | Nearest type was already Substance before training. Training corrected the radial relation so the parent became nearer the origin than the material. |
| Twenty materials | Saved `phase5b_type_check.json`; 16 train / four held out, one epoch, seven broad class names | Held-out type accuracy was already 4/4 before training and stayed 4/4. Parent-nearer-origin improved from 0/4 to 4/4. |
| Twenty-material train-set spread | Same saved JSON | Mean pairwise hyperbolic distance after training: **5.7265**, range **2.2297–7.3729**, over 16 training materials. |
| Twenty-five materials with real TBox | Recorded implementation-status table, not a matching complete saved metrics JSON | Held-out type accuracy **0% -> 100%** against a 21-class pool. |
| Material-to-crystal retrieval in that 25-material test | Same recorded table | Held-out **MRR 1.0, Hits@1 100%**, compared with a stated random MRR around 0.15. |
| Crowding in that test | Same recorded table | Mean pairwise distance **4.25 -> 7.08** after one epoch and **11.8** after eight epochs. |
| TBox radial ordering | Same recorded table | **10/10** children farther from the origin than their parents. |
| TBox parent-versus-sibling clustering | Same recorded table | Only **3/10** after one epoch and **4/10** after eight epochs. |

The apparent difference between “already 100% before training” and “0% -> 100%” is explained by different experiments and class pools. These should not be merged into a single before/after claim.

The 25-material results support a small proof of concept for instance typing and relation retrieval. They do not establish performance across all 5,000 materials, unseen chemistries, or downstream CIF generation.

### 7.6 Why we added a numerical side channel

The numerical probe tested material descriptions that differ mainly in band gap. Text representations barely distinguished even large changes:

| Comparison | Cosine similarity of text vector v |
|---|---:|
| Same material, band gap 0.00 vs 0.01 eV | 0.999837 |
| Same material, band gap 0.00 vs 8.00 eV | 0.999851 |
| LiMgP vs LiZnP with the same numeric features | 0.808382 |

In that probe, formula changes were visible while numerical magnitude was not. Band-gap nearest-neighbor agreement was **2/6 using text alone**, improving to **5/6 using the scaled numeric combination**.

The proposed exported representation is:

```text
v(a) = OnT representation of the material verbalization
x(a) = scaled numerical features
z(a) = concatenate(v(a), x(a))
```

The seven numeric channels are band gap, formation energy, energy above hull, bulk modulus, shear modulus, metallic flag, and stable flag. The one-material artifact records a 384-dimensional text representation plus seven features, giving **391 dimensions**.

Feature scaling matters: the probe's naive combination still gave cosine about 0.9955 for 0 versus 8 eV, whereas the scaled combination reduced it to about 0.3462. This is evidence for explicit numeric encoding in this controlled probe, not a learned property-prediction result.

**Geometry rule:** `v` is the hyperbolic representation; the concatenated `z` is an ordinary feature vector. We must not apply a Poincaré distance to `z` as though it were still a point in the same manifold. Any scaler must be fitted on training data for a proper evaluation.

### 7.7 What remained unfinished in k-Ont

The explicit 23 September status update lists:

- Full-scale 5,000-material training **not completed**.
- A 200-material attempt reaching only 20/127 steps in 17 minutes before termination, with approximately 94% swap usage on the development machine.
- The final `export_instance_embeddings.py` exporter and production numeric-concatenation export **not implemented**.
- Final k-Ont instance-vector integration into CrystaLLM **deferred in that workstream**.
- A need for stronger TBox clustering and the planned type-loss ablation.
- A polymorph lookup issue: choosing one material vector per formula discards alternative structures sharing that formula.

The present workspace contains the extraction/training scripts and small-scale artifacts, but no completed k-Ont instance export or k-Ont-conditioned generation comparison. Direct class injection and the later learned prefix do not fill this gap: both use TBox class vectors.

**Sources:** full k-Ont specification and status (`ONT_ABOX_EXTENSION.md`), original design (`ONT_ABOX_EXTENSION_original.md`), ABox training driver (`OnT/ont/data/train_abox.py`), 20-material result (`OnT/data/battgpt_abox/phase5b_type_check.json`), one-material result (`OnT/data/battgpt_abox_smoke/sit_below_check.json`), and numeric probe (`OnT/data/numeric_probe/results.json`).

## 8. Cathode-specific OnT-to-CrystaLLM pipeline

### 8.1 What was implemented

`BattGPT-Generation/` contains a more explicit modular generation pipeline:

| Stage | Purpose | Local evidence |
|---|---|---|
| A0 | Resolve local ontology catalogs and flatten imports | Source modules and merged ontology artifact. |
| A | Extract structure-family taxonomy, ancestor paths, usable roles, and example materials | Saved `taxonomy_roles.json` and eight `cathode_instances.json` entries. |
| B/C | Encode class, ancestor, and role slots into memory banks; apply a distinctiveness gate | Implementation and a saved zero-failure gate report. The current tensor file is empty. |
| D | Map hyperbolic points to tangent-space features | Curvature-aware projection implementation. |
| E | Add gated cross-attention to frozen CrystaLLM blocks | Adapter and injection modules. |
| F | Train the bridge and attention modules with next-token loss | Training code; the expected trained cathode adapter checkpoint is absent locally. |
| G | Generate and clean candidate CIFs | Ten saved candidates and a generation manifest. |
| H | Assess basic physical checks, inferred family consistency, and matches to local training structures | Saved 10-candidate validation report. |

The core conditioning mechanism is `h' = h + alpha * CrossAttention(h, memory)`, with a zero-initialized gate. This is designed to preserve the backbone's original computation at initialization. A learned geometry bridge maps the ontology representation into the generator's hidden dimension.

The source code uses the encoder's curvature, typically near `1/d` for these models. For the saved 384-dimensional class encoder, curvature is about **0.00260419**, giving a ball radius around **19.60**. Simplified documentation describing every representation as a unit-ball point should not replace the checkpoint's actual geometry.

### 8.2 Grounding and training data

Eight saved example instances span five families, including LiCoO2, LiNiO2, LiFePO4, NaFePO4, LiMn2O4, Li4Ti5O12, Na3V2(PO4)3, and a lithium-rich Ni/Mn oxide. These are grounding examples rather than a verified catalog of cathode-only materials; for example, a spinel family can include materials used in different battery roles.

The actual local CIF inventory is:

| Family | Train | Validation |
|---|---:|---:|
| Layered oxide | 30 | 5 |
| Spinel | 30 | 5 |
| Rock salt | 30 | 5 |
| Olivine | 2 | 2 |
| NASICON | 1 | 1 |
| **Total** | **93** | **18** |

There are also 20 general-evaluation CIFs. This training set is small and highly imbalanced. It does not provide comparable evidence across all nine ontology leaves.

### 8.3 TBox-only OnT training that was actually saved

`ont_dryrun.log` and the saved trainer state show a one-epoch CPU dry run on the merged TBox, with **359 training steps** and a 384-dimensional encoder.

| Metric | Saved value |
|---|---:|
| Axiom-ranking MRR | 0.130058 |
| Hits@1 | 0.044118 |
| Hits@10 | 0.317873 |
| Hits@100 | 0.670814 |
| Hierarchy diagnostic | 10/15 trios correctly ordered, 66.7% |
| Selected-class pairwise distance | Minimum 18.2797; mean 19.0465 |

The narrow distance range and incomplete ordering indicate an undertrained representation. These are ontology diagnostics, not material-generation success rates. A checkpoint was saved; the file is not evidence of a fully converged model.

The comparison note also records 4/18 tests failing at an earlier point because a trained checkpoint was missing. There is no saved complete rerun proving those failures all disappeared; this report does not claim that the entire test suite now passes.

### 8.4 The ten saved generation candidates

The validation report records:

| Target family | Candidates | Basic physical pass | Family-consistency pass | Accepted by both |
|---|---:|---:|---:|---:|
| Layered oxide | 2 | 2 | 2 | 2 |
| NASICON | 2 | 0 | 0 | 0 |
| Olivine | 2 | 0 | 0 | 0 |
| Rock salt | 2 | 1 | 2 | 1 |
| Spinel | 2 | 0 | 1 | 0 |
| **Total** | **10** | **3** | **5** | **3** |

The three physically accepted entries were marked novel relative to the local comparison set. Their formulas include **CoO and O2**, so acceptance here is not evidence that they are useful lithium cathodes.

Important implementation limits explain this:

- The inspected physical gate uses volume, density, and number of sites. Lithium presence and oxidation-state guesses are recorded but are **not required for acceptance**.
- That gate does not enforce the overlap/SMACT checks described in some documentation.
- The family classifier in `stage_h_validate.py` recognizes five families. The separate prefix classifier implements nine approximate family rules. The presentation's nine-family claim should not be applied indiscriminately to every validator.
- Stage H prefers the space-group number printed in the CIF header; it only falls back to coordinate-derived symmetry. A matching header is weaker evidence than a validated structural prototype.
- Stage G's family prompts already specify composition-related text and space-group symbols. Family agreement without a matched baseline can partly reflect the prompt.
- CIF cleaning can trim or repair malformed output. Raw and cleaned files should be retained separately in future studies.
- “Novel” in this report means unmatched to CIFs in the target family's local training directory; it does not mean absent from all materials databases.

### 8.5 Current reproducibility limits

Fresh artifact inspection found:

- `data/embeddings/memory_banks.pt` loads successfully but contains **an empty dictionary**.
- The expected `data/checkpoints/adapter_cathode_crystallm_large.pt` is absent.
- The small CrystaLLM checkpoint and one-epoch OnT checkpoint are present; the expected large CrystaLLM checkpoint is absent from its local directory.
- The encoder can fall back to deterministic pseudo-embeddings, and generation code can proceed with initialized adapter weights when a trained adapter is missing.

Consequently, the saved generation report is a historical output artifact whose exact trained state cannot be reconstructed from the current files. These observations do not erase the saved run, but they prevent attributing it confidently to a particular trained ontology adapter.

**Sources:** pipeline documentation (`BattGPT-Generation/docs/01_pipeline_stages.md`), encoder code (`BattGPT-Generation/models/ont_encoder.py`), generation code (`BattGPT-Generation/pipeline/stage_g_generate.py`), validation code (`BattGPT-Generation/pipeline/stage_h_validate.py`), saved validation report (`BattGPT-Generation/data/reports/generation_validation_report.json`), TBox dry-run log (`BattGPT-Generation/ont_dryrun.log`), and MP20 comparison note (`ONT_MP20_COMPARISON.md`).

## 9. Direct OnT injection: the three placements we tested

### 9.1 Purpose and setup

This experiment asked whether ontology vectors could affect CrystaLLM directly, without training a bridge or changing backbone weights. It is separate from the trainable cathode adapter and from k-Ont instance encoding.

Two concept-pool conditions were prepared:

| Pool | Meaning |
|---|---|
| **Needed** | 17 selected structure/battery concepts, including family roots, nine leaf families, CrystalStructure, CathodeActiveMaterial, Electrolyte, and SolidElectrolyte. |
| **Broader / “all”** | A reported pool of approximately 7,773 names/labels, capped to the first **128** vectors by the injection runner. |

The extraction code gathers labels and selected class-name fragments, adds the needed names, deduplicates, and **sorts alphabetically**. The old note saying “first 128 in ontology file order” is inaccurate. Also, this extracted name/label pool is not necessarily a one-to-one list of unique OWL classes.

Vectors are mechanically padded or truncated to the backbone dimension. That aligns tensor shapes, not their learned semantic coordinate systems. The extractor prefers a 1024-dimensional OnT checkpoint, then the 384-dimensional checkpoint, and otherwise uses deterministic pseudo-vectors. The surviving evaluation archive does not identify which path produced its vectors.

### 9.2 What the placements do

| Placement | Mechanism | Main observation |
|---|---|---|
| Token slot | Prepend vectors to token embeddings, using sequence positions/context | Large perturbation and frequent malformed CIFs. |
| Residual stream | Add ontology vectors to hidden activations at layer 8 | Small perturbation; little demonstrated useful steering. |
| K/V slot | Add fixed ontology keys and values in attention layers 4, 8, and 12 | Changes some outputs while retaining the saved syntax-validity rate. |

The recorded direct test used the minimal `data_` prompt, with no reference CIF lookup. This **does not** mean the pretrained backbone had never seen CIFs; it means no reference CIF was supplied to this intervention at generation time.

### 9.3 Ten-seed result, rechecked

The saved comparison uses seeds **101 through 110**, temperature **0.8**, top-k **10**, and the needed-concept condition.

| Condition | Saved CIFs accepted by project validator | Fresh check for this report |
|---|---:|---:|
| Vanilla | 10/10 | 10/10 |
| Token insertion | 3/10 | 3/10 |
| Residual addition | 10/10 | 10/10 |
| K/V insertion | 10/10 | 10/10 |

The project validator checks required lattice tags, fused/corrupt fields, an atom-site table, parsing, and permissive nonempty/volume/density conditions. A plain pymatgen parse accepted 6/10 token-insertion files, while the stricter project validator rejected three of those for fused fields. The **3/10** figure therefore refers to the project validator, not every possible parser configuration.

The residual condition has the same reduced compositions as vanilla in all ten cases. Six saved CIFs are byte-identical; the remaining files differ in text. The K/V condition changes reduced compositions in three seeds: KHfMg8 -> YHfMg8, KPb -> K2PbCl6, and KMgSi -> KMgFe. These are output effects, not cathode-generation successes.

### 9.4 Perturbation measurements

The master comparison records the following prompt-logit L2 drifts:

| Placement | Broader 128-vector pool | Needed 17-vector pool |
|---|---:|---:|
| Token insertion | 291.4835 | 300.8073 |
| Residual addition | 0.9828 | 1.0028 |
| K/V insertion | 3.6438 | 2.3084 |

The more detailed K/V note records a different measurement run: L2 **3.8893 / 5.2764** for broader/needed vectors and attention mass **99.37% / 95.50%**. These numbers should be reported as separate recorded measurements, rather than averaged into one result. Latency also varies across the notes and is not a controlled speed benchmark.

The vanilla baseline is deterministic on the identical prompt before sampling: prompt-logit drift is zero. A separate 20-seed test gives a cross-trajectory step-one L2 range of 0–30.9650. That range is descriptive of sampled trajectories; it is **not a statistical significance threshold for same-prompt injection**, and nonzero drift alone does not show beneficial semantics.

### 9.5 Did the ontology concept actually steer the output?

Three concept subsets were compared across ten matched seeds:

- Layered oxide + oxide parent + cathode concept.
- Spinel + oxide parent + cathode concept.
- Olivine + polyanion parent + cathode concept.

Layered and spinel produced the same space-group trajectories in all ten cases. Olivine differed in two cases. The old notes interpret this as partial directionality, but the conservative conclusion is **sensitivity to vector choice**, not reliable generation of the requested family.

The random-vector control is particularly informative:

| Diagnostic | OnT vectors | Norm-matched random vectors |
|---|---:|---:|
| Prompt attention mass on 17 added slots | 95.50% | 95.64% |
| Attention mass at sequence length 30 | 66.99% | 66.94% |
| Prompt-logit L2 drift | 5.2764 | 2.4712 |

The added slots attract almost the same attention even when their contents are random. Raw concept vectors are used as both keys and values, bypassing CrystaLLM's learned key/value projections. High attention mass therefore cannot be treated as evidence that the model understands the ontology.

**Result:** K/V insertion was the most promising direct placement for preserving CIF syntax while influencing generation. Ontology-specific improvements over random vectors and wrong concepts were not established.

**Sources:** master direct-injection study (`exp_result.md`), K/V diagnostics (`BattGPT-Generation/experiments/direct_ont_injection/kv_slot/README.md`), baseline variance (`BattGPT-Generation/experiments/direct_ont_injection/shared/baseline_variance.md`), extractor (`BattGPT-Generation/experiments/direct_ont_injection/extract_ont_vectors.py`), and validator (`BattGPT-Generation/experiments/direct_ont_injection/shared/cif_validator.py`).

## 10. Larger direct-injection evaluation: 583 structures

### 10.1 What is available

`evaluate_results.zip` contains **59 JSON files with 583 entries** across vanilla, needed K/V, and broader K/V. Its 20 target labels match the 20 unique formulas in `final_candidates.csv`, with parentheses encoded as underscores in filenames.

The original target-specific generation script, run manifest, injected vectors, and checkpoint hashes are absent from this archive. The inspected direct-injection runners do not produce these exact target-specific JSONs. Therefore the filenames support grouping by experiment condition, but cannot establish the full generation provenance.

For this report, the extraction script was rerun to a temporary output and the array lengths, actual compositions, reported hull energies, and novelty flags were checked. We use the actual entry composition, never the filename, to describe the generated formula.

### 10.2 Full-archive totals

| Mode | Entries | Marked novel | Negative reported hull | Novel with 0–0.05 eV/atom | Novel with 0–0.10 eV/atom |
|---|---:|---:|---:|---:|---:|
| Vanilla | 187 | 181 | 11 | 0 | 8 |
| Needed K/V | 198 | 190 | 14 | 1 | 9 |
| Broader K/V | 198 | 190 | 15 | 1 | 14 |
| **Total** | **583** | **561** | **40** | **2** | **31** |

Across all modes:

- **561/583 = 96.2%** are marked novel by the evaluator.
- There are **57 distinct reduced formulas**, not 561 independently established new materials.
- All **583** have `structure_validity=true`; **430/583** have `comp_validity=true`.
- **221** entries lack oxygen and **54** lack lithium.
- **388** entries have the archive's `unique` flag. The relationship between uniqueness fields and grouping scope is not documented sufficiently to turn this into an independently verified unique-material count.
- **65** entries have `novel_unique_stable=true`; this is the archive's combined evaluator flag, not a separately confirmed discovery count.
- The JSON `stable` flag is true for **90** entries, including the 40 negative-hull entries. Of those 90, 71 are marked novel. Excluding negative hulls leaves **31 novel entries** in the nonnegative 0–0.10 eV/atom interval.

### 10.3 Fairer comparison on shared target labels

Vanilla lacks `Li2Mn(NiO2)3`, so the shared comparison uses 19 targets. Evaluated counts also differ slightly because not every file has ten entries.

| Metric | Vanilla | Needed K/V | Broader K/V |
|---|---:|---:|---:|
| Evaluated entries | 187 | 188 | 188 |
| Marked novel | 181 (96.8%) | 180 (95.7%) | 180 (95.7%) |
| Novel, nonnegative hull <=0.05 | 0 | 1 | 1 |
| Novel, nonnegative hull <=0.10 | 8 (4.3%) | 9 (4.8%) | 14 (7.4%) |
| Of the previous row, containing Li and O | 7 | 9 | 8 |
| Exact target reduced-formula matches | 17/187 (9.1%) | 17/188 (9.0%) | 19/188 (10.1%) |
| Containing every target element | 45/187 (24.1%) | 37/188 (19.7%) | 48/188 (25.5%) |

The broader pool has the highest raw near-hull novel count, but its chemistry-filtered Li/O count is eight, versus nine for needed K/V and seven for vanilla. Neither K/V condition has a novel nonnegative <=0.10 entry containing **all four of Li, Mn, Ni, and O**. Vanilla has one such entry, although it still differs from its target stoichiometry.

### 10.4 Most notable low-hull entries

Only two entries are both marked novel and in the nonnegative 0–0.05 eV/atom range:

| Actual formula | Mode | Reported hull, eV/atom | Source target | Interpretation |
|---|---|---:|---|---|
| **Li4Mn3O5** | Needed K/V | **0.040867** | Li4Mn3O5 | Retains this target's formula and contains Li/O; a computational follow-up candidate. |
| **Mn2Ni5** | Broader K/V | **0.031707** | LiMn2NiO5 | Missing both Li and O; cannot be counted as a successful lithium-oxide cathode output. |

Several other near-hull outputs collapse toward Li2Mn2O3 or Li4Mn3O5, and some broader-pool outputs become oxygen-free alloys. Repeated rows or formulas must not be counted as distinct discoveries without structural deduplication.

### 10.5 What this result supports

It supports the observations that injection changes the sampled distribution and that the broader pool produced more evaluator-marked near-hull novel entries in this archive. It does **not** establish:

- A substantial novelty-rate improvement; novelty is already around 96% in vanilla.
- Reliable retention of target composition or requested family.
- A causal benefit from ontology meaning rather than extra attention slots or generic vector perturbation.
- New experimentally validated materials.
- That the provided energies came from independently rerun DFT. The archive contains energy-bearing entries and compatibility metadata, but that alone does not establish the calculation method or reference-hull construction.

The 40 negative reported hull energies require a reference-hull check. They may reflect comparison to an existing/reference hull rather than a hull rebuilt including new candidates, or an energy/reference inconsistency. They should be retained as reported values and investigated, not silently clamped or counted as confirmed extra-stable discoveries.

**Sources:** existing evaluation summary (`EVALUATE_RESULTS_SUMMARY.md`), extraction script (`analyze_evaluate_results.py`), extracted rows (`evaluate_results_extracted.csv`), and original archive (`evaluate_results.zip`). Appendix B gives a per-target comparison.

## 11. Learned OnT prefix: addressing the raw-injection mismatch

### 11.1 Why we built it

Direct K/V insertion puts raw ontology numbers into a representation space the generator was never trained to interpret. The later `ont_prefix/` work adds a trainable map while keeping CrystaLLM frozen.

Its mechanism is:

1. Map the OnT point to tangent space using the configured curvature.
2. Apply LayerNorm and an MLP to produce four virtual tokens, with learned layer offsets.
3. Pass those virtual tokens through each layer's frozen normalization and QKV projection, so their keys/values use CrystaLLM's own coordinate system.
4. Add them as attention slots without shifting CIF token positions.
5. Learn per-layer/per-head attention biases, initialized near -8 to start close to vanilla.
6. Train with next-token loss, dropping conditioning on 15% of examples; sampling supports classifier-free guidance.

The small-model prefix has roughly 0.6 million trainable parameters. This is a learned attention prefix, not the disruptive raw sequence-token insertion in Section 9.

### 11.2 Data coverage investigation

The saved labeling CSVs were recounted for this report.

| Dataset | Structures inspected | Rule-labeled | Family counts |
|---|---:|---:|---|
| MP20, all splits | 45,229 | **584 (1.29%)** | Spinel 201; perovskite 185; rock salt 151; layered 45; argyrodite 2. |
| MPTS52 sample | 4,500 | **39 (0.87%)** | Rock salt 12; spinel 10; perovskite 10; olivine 4; NASICON 2; layered 1. |

The MP20 labeled counts by split are:

| Family | Train | Validation | Test |
|---|---:|---:|---:|
| Spinel | 121 | 48 | 32 |
| Perovskite | 117 | 36 | 32 |
| Rock salt | 90 | 29 | 32 |
| Layered oxide | 32 | 5 | 8 |
| Argyrodite | 2 | 0 | 0 |

These are weak labels from composition and space-group rules, not a manually validated structural dataset. The zero counts for olivine, NASICON, LGPS, and garnet under this rule set show a practical coverage problem; they should not be promoted into a universal claim that every possible representation or polymorph of those families is forbidden by a cell-size limit.

The earlier single-material MP20 comparison also exposed a text/structure mismatch: the LiMn2O4 benchmark row has a spinel space-group label, while its stored CIF is expanded in P1. Correct preprocessing is necessary before drawing conclusions about what symmetry information the language model sees.

### 11.3 Saved smoke-training results

The recorded smoke setup uses the small 8-layer, 512-hidden-dimensional CrystaLLM checkpoint, nine exported 384-dimensional OnT class vectors, 162 training examples, 29 validation examples, 120 steps, batch size four, one training seed, and the one-epoch OnT model.

| Prefix training vectors | Right-vector validation loss | Wrong-vector loss | No-prefix loss | Wrong minus right |
|---|---:|---:|---:|---:|
| OnT | 0.164 | 0.187 | 0.900 | 0.023 |
| Random class vectors | 0.183 | 0.532 | 0.900 | 0.349 |

Those losses are recorded in the implementation note. The matching prefix checkpoints are present, and their saved arguments confirm the short training configuration.

Much of the improvement occurs even with the wrong vector, suggesting generic adaptation to the narrow CIF subset. Random class vectors give a larger right/wrong gap in this smoke test, so this is not evidence that OnT geometry adds value over a class identifier.

### 11.4 Saved free-running evaluation

The saved JSON evaluates three samples per family/condition, with formula prompts, guidance 1.0, and a 600-token limit:

| Target | Vanilla valid | Right OnT vector valid | Wrong vector valid | Random test vector valid |
|---|---:|---:|---:|---:|
| Spinel | 3/3 | 0/3 | 1/3 | 3/3 |
| Layered oxide | 3/3 | 0/3 | 1/3 | 0/3 |

**All conditions have zero requested-family and zero expected-space-group success in this saved evaluation.** The “random” column here is a random-vector input to the saved OnT-trained prefix; it is distinct from training a separate prefix on random class vectors in the previous table.

The run demonstrates the same broader issue seen in the HGT work: low teacher-forced loss can coexist with poor sampled output.

### 11.5 Engineering issues already identified

The smoke work corrected CIF line filtering, terminal `data_` token handling, and an overly disruptive initial prefix. The recorded initial maximum logit difference fell from roughly 1.8 to roughly 0.1. This initialization is close to vanilla, not an exact zero-output gate invariant.

The implementation supports OnT/random/one-hot training controls, held-out-family experiments, and guidance. Longer runs, repeated training seeds, and successful family-generation comparisons were proposed, but no corresponding completed results were found locally.

**Sources:** prefix implementation/status (`ont_prefix/IMPLEMENTATION_PLAN.md`), prefix module (`ont_prefix/prefix.py`), family rules (`ont_prefix/families.py`), saved evaluation (`ont_prefix/runs/smoke_ont/eval.json`), and the label/checkpoint artifacts under `ont_prefix/runs/`.

## 12. Downstream MatterGen, screening, and candidate selection

### 12.1 What the phase presentation reports

The team presentation describes a separate oxidation-state-conditioned MatterGen track:

- Extract lithium/transition-metal/oxygen examples from MP20.
- Assign oxidation states with bond-valence-based analysis.
- Remove ambiguous or fractional oxidation-state labels.
- Add oxidation-state encodings through adapter modules while retaining a frozen pretrained generator.
- Enumerate feasible oxidation-state configurations for candidate formulas and generate structures under those conditions.

The exact filtered training-set size, trained adapter checkpoint, and training log are not present in this workspace. This is presentation-reported project progress.

### 12.2 Reported generation and screening funnel

| Stage | Remaining | What the presentation says |
|---|---:|---|
| Initial Li–TM–O generation | 1,000 structures | Composition filtering produced 120 formulas. |
| Oxidation-state enumeration | 146 formula/configuration pairs | Twenty generated structures per pair. |
| Oxidation-state-conditioned generation | **2,920** | 1,000 mismatches; 1,920 match the requested oxidation-state configuration. |
| Oxidation-state consistency | **1,920 (65.75%)** | Configuration matched according to the reported check. |
| MatterSim MLFF screening | **580** | Reported hull energy <=0.10 eV/atom after relaxation/screening. |
| Stable, unique, novel screening | **99** | Deduplication and novelty filtering reported. |
| DFT-selected shortlist | **29** | Reported hull energy <=0.03 eV/atom and electrochemical analysis. |

These are distinct from the 583-entry direct-injection evaluation. The counts should not be combined into one experiment or attributed to direct OnT injection.

MatterGen's official implementation also distinguishes its MLFF-based evaluation from the DFT evaluation used in its publication. That distinction reinforces why the project's screening method and reference energies need explicit run-level provenance. [Official MatterGen evaluation documentation](https://github.com/microsoft/mattergen).

### 12.3 What the local candidate CSV confirms

`final_candidates.csv` contains **29 configurations across 20 unique formulas**, with columns for configuration ID, formula, theoretical capacity, theoretical average OCV, formation energy, and reported hull energy.

| Quantity | Range across the 29 rows |
|---|---|
| Theoretical capacity | 84.29–531.68 mAh/g |
| Theoretical average OCV | 2.368–4.033 V |
| Formation energy | -2.2013 to -1.6326 eV/atom |
| Reported hull energy | -0.1867 to 0.0227 eV/atom |

Twenty rows have negative reported hull energies. The table is preserved exactly in Appendix A, but those values need a defined reference-hull convention before being interpreted as conventional energy above the final convex hull. Some configuration IDs also use unusual formal oxidation-state assignments; the CSV alone does not establish their chemical realization.

### 12.4 Selected Li3Mn2NiO6 candidate

The CSV and presentation agree on this selected row:

| Property | Recorded value |
|---|---:|
| Formula | **Li3Mn2NiO6** |
| Theoretical capacity | **281.74 mAh/g** |
| Theoretical average OCV | **3.451 V** |
| Formation energy | **-1.9818 eV/atom** |
| Reported hull energy | **0.0227 eV/atom** |
| Configuration label | Li(+1), Mn(+4), Ni(+1), O(-2) |

The phase presentation states that Li3Mn2NiO6 was synthesized and characterized by XRD. This report records that as a **team-reported experimental milestone**. It does not independently verify phase purity, the formal oxidation-state label, or electrochemical performance: no synthesis notebook, XRD raw pattern/refinement, raw DFT calculation directory, or cycling data was found locally.

The capacity and voltage in the table are explicitly theoretical. They should not be presented as measured device performance.

### 12.5 Where the tracks still need to connect

The presentation's milestone slide explicitly proposes seeding MatterGen with formulas from ontology-conditioned CrystaLLM. The shared 20-formula set between the shortlist and the injection evaluation shows overlap in targets, but does not prove the direction of that handoff or establish that the selected candidate originated from ontology-guided generation.

A completed end-to-end claim needs the exact upstream CIF/formula, conditioning vector, run ID, downstream configuration, relaxed structure, calculation provenance, and experimental sample linked together.

**Sources:** [candidate CSV](final_candidates.csv) and the phase presentation, slides 22–27. The presentation's screening slide was also visually checked for this review.

## 13. What we have learned across all experiments

### Knowledge representation and generation are separate achievements

We have made meaningful progress in ontology construction, KG population, typed/numerical graph representation, and instance encoding. These are valuable even though consistent generator steering remains unresolved.

### TBox and ABox solve different conditioning needs

The structure-family vector says what type of structure is wanted. A k-Ont instance vector can carry information about a particular material and its relations. Neither should be substituted for the other in a progress claim. So far, the local generator experiments predominantly use HGT instance vectors or OnT class vectors; a completed k-Ont instance-to-generation result is missing.

### Syntax preservation is necessary but insufficient

The 10/10 K/V result is useful because it avoids the dramatic disruption of raw token insertion. However, vanilla already scored 10/10, and outputs such as KPbBr4 or oxygen-free alloys do not demonstrate the desired cathode chemistry.

### Attention and logit drift are mechanism diagnostics

Nonzero drift shows that the intervention affects computation. Attention mass shows that added slots are read. Neither alone establishes correct use of ontology semantics; matched random slots attract nearly identical attention mass.

### Teacher-forced loss must be checked against sampled behavior

Both HGT adapters and the learned OnT prefix showed cases where validation loss fell while generated site rows or full CIF validity deteriorated. Generation probes must remain a separate evaluation target.

### Numeric properties need explicit handling

The band-gap probe provides a concrete reason to preserve numerical features outside plain language embeddings. Scaling and train-only preprocessing must be part of the final representation pipeline.

### Dataset and evaluation definitions limit the conclusions

Only a small part of MP20 receives the current structure-family labels. Different branches use different family rules and different validity/novelty checks. Rates from these experiments are not interchangeable, and a printed space group is not sufficient proof of a prototype.

## 14. Current status by component

| Component | Status supported by evidence | Main remaining gap |
|---|---|---|
| Battery ontology | Local 0.3.0 schema present; newer 0.3.2 claimed in slides | Reconcile versions, recover reasoner logs, evaluate competency questions. |
| Populated 5,000-material KG | Construction and validation documented | Recover original large artifacts and rerun integrity checks. |
| HGT encoder | Completed 30-epoch run preserved in Git | Weak ranking; source directory deleted in working tree. |
| HGT-conditioned CrystaLLM | Multiple recorded experiments | Reliable CIF syntax and broader controlled comparison. |
| TBox OnT encoder | One-epoch checkpoint and diagnostics present | Stronger hierarchy and converged training. |
| k-Ont extraction and training | Implemented; small-scale results | Full-scale training, stronger clustering, completed export. |
| k-Ont numeric representation | Controlled probe supports a scaled side channel | Integrate export with missing-value/scaler provenance. |
| k-Ont -> CrystaLLM | Planned in the extension work | No completed instance-conditioned generation result found. |
| Cathode memory-bank adapter | Code and historical candidate report | Current empty memory bank; missing trained adapter and large backbone. |
| Raw token injection | Tested; poor saved validity | Not supported as a successful raw conditioning route. |
| Raw residual injection | Tested; syntax retained | Little useful steering demonstrated. |
| Raw K/V injection | Tested; most promising direct placement | Semantics versus random-slot effect unresolved. |
| Larger injection evaluation | 583 entries inspected and recalculated | Composition drift, missing run provenance, hull/novelty definitions. |
| Learned OnT prefix | Implemented; smoke checkpoints and evaluation present | Sampling validity, family accuracy, longer controlled training. |
| MatterGen oxidation-state track | Generation/screening described in slides; shortlist CSV present | Recover trained model and raw computation records. |
| Experimental Li3Mn2NiO6 | Synthesis/XRD reported by team | Raw characterization and measured battery performance absent locally. |
| Complete knowledge-to-experiment chain | Intended architecture | Traceable connection and controlled evidence of ontology benefit. |

## 15. Next work needed to turn progress into a defensible result

These are recommendations from this review, not work claimed as already completed.

1. **Recover and freeze provenance.** Restore the large KG/tensors, correct ontology version, real concept vectors, backbone and adapter checkpoints, and original generation/evaluation scripts. Save explicit manifests with hashes, vector source, curvature, prompts, seeds, and preprocessing settings. Research runs should fail if a trained component is missing instead of silently substituting pseudo-vectors or an unweighted model.
2. **Complete k-Ont independently before blaming the generator.** Train on suitable hardware, evaluate held-out typing and material-to-crystal retrieval against proper baselines, report electrode-role performance, improve parent/sibling clustering, and run the type-loss ablation. Use splits that control formula/polymorph leakage.
3. **Finish instance-vector export.** Export `v`, scaled numeric features, masks, formula/MP-ID lookup, provenance, and an explicit polymorph policy. Keep hyperbolic computations on `v` only.
4. **Make evaluation chemistry-aware.** Require target elements and stoichiometry when appropriate; record raw versus cleaned CIFs; use coordinate-derived symmetry and stronger prototype checks; separate parseability, chemistry, structural validity, family match, uniqueness, novelty, and stability.
5. **Run a matched intervention study.** For each target, compare vanilla, right concept, wrong concept, and norm-matched random input using the same prompts and seeds. Use at least 50–100 samples per target and repeat training across at least three seeds where training is involved.
6. **Test whether ontology geometry adds anything beyond labels.** Use otherwise matched OnT, random-class, and one-hot prefix models, plus a held-out-family test. Evaluate free-running generation, not only validation loss.
7. **Resolve the energy reference.** Document whether each result uses MLFF or DFT, which compatibility corrections/reference set apply, how hulls are constructed, and why negative hull values appear. Independently inspect the Li4Mn3O5 near-hull entry and deduplicate repeated candidates.
8. **Close the downstream handoff.** Link a verified ontology-conditioned output to an oxidation-state configuration, MatterGen output, relaxed/DFT structure, and experimental sample. Add raw XRD and electrochemical data for any claim beyond theoretical capacity and voltage.

## 16. Review performed for this report

The following checks were completed without changing existing experiment outputs:

- Read project studies, specifications, pipeline documentation, and implementation code.
- Read local Git history and recovered the deleted HGT training summary, CSV, and export metadata through `git show`.
- Extracted the phase-presentation text and visually inspected its candidate-screening slide.
- Recomputed the 583-row archive extraction into a temporary CSV, leaving the existing CSV intact.
- Recounted per-mode novelty/hull statistics, common target labels, missing Li/O, and actual composition retention.
- Recounted MP20/MPTS52 labels and local train/validation/general CIF inventory.
- Parsed both standalone ontology copies without fetching imports and checked their actual counts/version.
- Opened the saved prefix/class-vector tensors with restricted weight loading and checked configuration metadata.
- Confirmed that the current memory-bank tensor is an empty dictionary.
- Reran the direct-injection CIF validator on all 40 saved files; reproduced 10/10, 3/10, 10/10, and 10/10.
- Compared saved direct-injection formulas and file contents to the vanilla files.
- Cross-checked the shortlist's 29 configurations, 20 formulas, value ranges, and Li3Mn2NiO6 row.

This is a source and artifact review, not a new training/evaluation campaign. No complete repository test suite was rerun, and no missing historical result was inferred from code existence alone.

## 17. Source map and reproducibility references

| Topic | Primary local sources |
|---|---|
| KG scale and traceability | Statistics (`output/statistics_report.md`), metadata (`output/metadata.json`), manifest (`output/dataset_manifest.json`), validation (`output/validation_report.md`), reconstruction (`output/reconstruction_report.md`), final audit (`output/final_stage23_verification.md`). |
| Ontology and grounding | Standalone TTL (`batt-updated/battgpt_v0.3.0.ttl`), taxonomy (`BattGPT-Generation/data/abox/taxonomy_roles.json`), eight grounding examples (`BattGPT-Generation/data/abox/cathode_instances.json`). |
| HGT history | Experiment study (`HGT_CRYSTALLM_EXPERIMENT_STUDY.md`), integration (`HGT_CRYSTALLM_INTEGRATION.md`), KG context code (`CrystaLLM/crystallm/kg_context.py`). |
| Encoder research | Survey (`KG_ENCODER_SURVEY.md`); saved OnT, statistical-EL, and HCOE PDFs. |
| k-Ont | Full extension specification (`ONT_ABOX_EXTENSION.md`), original specification (`ONT_ABOX_EXTENSION_original.md`), training driver (`OnT/ont/data/train_abox.py`), numeric result (`OnT/data/numeric_probe/results.json`), 20-material result (`OnT/data/battgpt_abox/phase5b_type_check.json`). |
| Cathode adapter pipeline | README (`BattGPT-Generation/README.md`), stage documentation (`BattGPT-Generation/docs/01_pipeline_stages.md`), generation manifest (`BattGPT-Generation/data/cifs/generated/generation_manifest.json`), validation report (`BattGPT-Generation/data/reports/generation_validation_report.json`), compatibility patches (`BattGPT-Generation/PATCHES.md`). |
| TBox model and data investigation | Dry-run log (`BattGPT-Generation/ont_dryrun.log`), MP20 comparison (`ONT_MP20_COMPARISON.md`). |
| Direct injection | Master results (`exp_result.md`), K/V details (`BattGPT-Generation/experiments/direct_ont_injection/kv_slot/README.md`), baseline (`BattGPT-Generation/experiments/direct_ont_injection/shared/baseline_variance.md`), proposed follow-up (`next.md`). |
| Larger evaluation | Summary (`EVALUATE_RESULTS_SUMMARY.md`), script (`analyze_evaluate_results.py`), rows (`evaluate_results_extracted.csv`), ZIP (`evaluate_results.zip`). |
| Learned prefix | Implementation and results (`ont_prefix/IMPLEMENTATION_PLAN.md`), evaluation JSON (`ont_prefix/runs/smoke_ont/eval.json`), MP20 labels (`ont_prefix/runs/labels.csv`), MPTS52 sample labels (`ont_prefix/runs/labels_mpts52.csv`). |
| Candidate shortlist | [29-row CSV](final_candidates.csv). |

Presentation source: the local phase deck below, especially slides 5–16 for ontology/k-Ont context and slides 22–27 for downstream results. Its scientific results are attributed to the presentation wherever raw verification is unavailable.

Phase 2 presentation (`Phase2_Presentation_Final.pdf`)

The missing HGT working-tree files can still be inspected without restoring or modifying them:

```bash
git show 77b4a7c:HGT-Pipeline/battery_hgt/outputs/battery_v2/training_summary.json
git show 77b4a7c:HGT-Pipeline/battery_hgt/outputs/battery_v2/training_log.csv
git show 77b4a7c:HGT-Pipeline/battery_hgt/models/battery_v2/export_package/meta.json
```

Supporting upstream references establish method context, not our experimental success: [OnT](https://arxiv.org/abs/2507.14334), [CrystaLLM](https://www.nature.com/articles/s41467-024-54639-7), and [MatterGen](https://www.nature.com/articles/s41586-025-08628-5).


## Appendix A. Complete saved 29-configuration shortlist

Values are reproduced from `final_candidates.csv`. Capacity and OCV are theoretical. Hull and formation energies are in eV/atom. The configuration identifier is retained to distinguish repeated formulas; it is an input/output label, not independent experimental oxidation-state evidence. Negative hull values are reported without reinterpretation.

| # | Configuration identifier | Formula | Capacity, mAh/g | OCV, V | Formation energy | Reported hull |
|---|---|---|---:|---:|---:|---:|
| 1 | `LiMn2NiO4_Li1p-Mn3p-Ni1p-O2-_gen` | LiMn2NiO4 | 111.9 | 4.033 | -2.0592 | -0.1867 |
| 2 | `Li2Mn2O3_Li1p-Mn2p-O2-_gen` | Li2Mn2O3 | 312.09 | 2.695 | -2.2013 | -0.1822 |
| 3 | `LiMn2NiO4_Li1p-Mn2p-Ni3p-O2-_gen` | LiMn2NiO4 | 111.9 | 3.705 | -2.0182 | -0.1458 |
| 4 | `Li2Mn3NiO6_Li1p-Mn2p-Ni4p-O2-_gen` | Li2Mn3NiO6 | 160.78 | 3.533 | -2.0941 | -0.1287 |
| 5 | `Li2Mn3NiO6_Li1p-Mn3p-Ni1p-O2-_gen` | Li2Mn3NiO6 | 160.78 | 3.528 | -2.0933 | -0.1279 |
| 6 | `Li4Mn3O5_Li1p-Mn2p-O2-_gen` | Li4Mn3O5 | 393.31 | 2.399 | -2.0832 | -0.0561 |
| 7 | `Li2Mn2Ni5O9_Li1p-Mn3p-Ni2p-O2-_gen` | Li2Mn2Ni5O9 | 95.51 | 3.393 | -1.6789 | -0.0508 |
| 8 | `LiMnNi3O5_Li1p-Mn3p-Ni2p-O2-_gen` | LiMnNi3O5 | 84.29 | 3.385 | -1.6326 | -0.0463 |
| 9 | `LiMnNiO3_Li1p-Mn4p-Ni1p-O2-_gen` | LiMnNiO3 | 158.99 | 3.25 | -1.8825 | -0.0451 |
| 10 | `Li2Mn3(NiO4)2_Li1p-Mn4p-Ni1p-O2-_gen` | Li2Mn3(NiO4)2 | 126.4 | 3.562 | -1.9066 | -0.0438 |
| 11 | `Li2Mn3(NiO4)2_Li1p-Mn2p-Ni4p-O2-_gen` | Li2Mn3(NiO4)2 | 126.4 | 3.562 | -1.9066 | -0.0438 |
| 12 | `LiMnNiO3_Li1p-Mn3p-Ni2p-O2-_gen` | LiMnNiO3 | 158.99 | 3.239 | -1.8807 | -0.0433 |
| 13 | `Li3Mn3(NiO4)2_Li1p-Mn3p-Ni2p-O2-_gen` | Li3Mn3(NiO4)2 | 186.55 | 3.254 | -1.9523 | -0.0364 |
| 14 | `Li2Mn2NiO5_Li1p-Mn3p-Ni2p-O2-_gen` | Li2Mn2NiO5 | 204.24 | 3.277 | -1.9982 | -0.0352 |
| 15 | `LiMnNiO3_Li1p-Mn2p-Ni3p-O2-_gen` | LiMnNiO3 | 158.99 | 3.184 | -1.8716 | -0.0341 |
| 16 | `Li2Mn2NiO5_Li1p-Mn2p-Ni4p-O2-_gen` | Li2Mn2NiO5 | 204.24 | 3.266 | -1.9961 | -0.0331 |
| 17 | `LiMn2NiO5_Li1p-Mn3p-Ni3p-O2-_gen` | LiMn2NiO5 | 104.9 | 3.714 | -1.9048 | -0.0268 |
| 18 | `LiMn2NiO5_Li1p-Mn4p-Ni1p-O2-_gen` | LiMn2NiO5 | 104.9 | 3.714 | -1.9047 | -0.0268 |
| 19 | `Li3Mn2Ni3O7_Li1p-Mn4p-Ni1p-O2-_gen` | Li3Mn2Ni3O7 | 192 | 2.657 | -1.7674 | -0.0025 |
| 20 | `Li3Mn2Ni3O8_Li1p-Mn5p-Ni1p-O2-_gen` | Li3Mn2Ni3O8 | 184.93 | 3.454 | -1.8063 | -0.0005 |
| 21 | `Li2Mn(NiO2)2_Li1p-Mn2p-Ni2p-O2-_gen` | Li2Mn(NiO2)2 | 214.24 | 2.46 | -1.7125 | 0.004 |
| 22 | `Li2MnNiO3_Li1p-Mn2p-Ni2p-O2-_gen` | Li2MnNiO3 | 305.41 | 2.466 | -1.854 | 0.0074 |
| 23 | `Li2Mn(NiO2)3_Li1p-Mn7p-Ni1p-O2-_gen` | Li2Mn(NiO2)3 | 157.24 | 3.62 | -1.6818 | 0.0088 |
| 24 | `Li3Mn2Ni3O8_Li1p-Mn2p-Ni3p-O2-_gen` | Li3Mn2Ni3O8 | 184.93 | 3.389 | -1.7942 | 0.0116 |
| 25 | `Li2MnO2_Li1p-Mn2p-O2-_gen` | Li2MnO2 | 531.68 | 2.368 | -2.0241 | 0.0143 |
| 26 | `LiMnO2_Li1p-Mn3p-O2-_gen` | LiMnO2 | 285.49 | 3.156 | -2.1349 | 0.0164 |
| 27 | `Li2Mn2Ni3O8_Li1p-Mn4p-Ni2p-O2-_gen` | Li2Mn2Ni3O8 | 125.29 | 3.665 | -1.7246 | 0.0187 |
| 28 | `Li2Mn(NiO2)3_Li1p-Mn4p-Ni2p-O2-_gen` | Li2Mn(NiO2)3 | 157.24 | 3.542 | -1.6687 | 0.0219 |
| 29 | `Li3Mn2NiO6_Li1p-Mn4p-Ni1p-O2-_gen` | Li3Mn2NiO6 | 281.74 | 3.451 | -1.9818 | 0.0227 |


## Appendix B. Per-target direct-injection evaluation

Each cell gives **novel entries with nonnegative reported hull <=0.10 eV/atom / all evaluated entries for that target and mode**. A target is the filename label, not a guarantee that the output has that composition. This table explains where the aggregate counts come from; it is not a family-success table.

| Target label | Vanilla | Needed K/V | Broader K/V |
|---|---:|---:|---:|
| Li2Mn2Ni3O8 | 0/10 | 0/9 | 0/8 |
| Li2Mn2Ni5O9 | 0/10 | 0/10 | 0/10 |
| Li2Mn2NiO5 | 0/9 | 0/10 | 0/10 |
| Li2Mn2O3 | 0/10 | 1/10 | 2/10 |
| Li2Mn3NiO6 | 0/10 | 0/10 | 4/10 |
| Li2Mn3(NiO4)2 | 0/10 | 0/10 | 0/10 |
| Li2MnNiO3 | 1/10 | 4/10 | 3/10 |
| Li2MnO2 | 0/10 | 0/10 | 0/10 |
| Li2Mn(NiO2)2 | 0/10 | 0/9 | 0/10 |
| Li2Mn(NiO2)3 | Missing | 0/10 | 0/10 |
| Li3Mn2Ni3O7 | 0/10 | 0/10 | 0/10 |
| Li3Mn2Ni3O8 | 0/10 | 0/10 | 0/10 |
| Li3Mn2NiO6 | 0/10 | 0/10 | 0/10 |
| Li3Mn3(NiO4)2 | 1/10 | 0/10 | 0/10 |
| Li4Mn3O5 | 3/10 | 4/10 | 2/10 |
| LiMn2NiO4 | 0/10 | 0/10 | 0/10 |
| LiMn2NiO5 | 1/8 | 0/10 | 1/10 |
| LiMnNi3O5 | 0/10 | 0/10 | 1/10 |
| LiMnNiO3 | 2/10 | 0/10 | 1/10 |
| LiMnO2 | 0/10 | 0/10 | 0/10 |


## Appendix C. All 31 evaluator-marked novel entries at nonnegative hull <=0.10 eV/atom

These are entries, not 31 proven unique materials. Repeated formulas can represent duplicates or different structures; the archive must be structurally deduplicated before counting discoveries. Entry indexes are zero-based indexes into the corresponding JSON arrays. The source JSON name is `samples_<mode>_<encoded target>.json` under `evaluate_results/`.

| Mode | Filename target | Entry index | Actual reduced formula | Reported hull, eV/atom | Contains Li and O? |
|---|---|---:|---|---:|---|
| `vanilla` | LiMn2NiO5 | 6 | Mn2Ni5 | 0.063748 | No |
| `vanilla` | Li3Mn3(NiO4)2 | 9 | Li3Mn3Ni2O2 | 0.068256 | Yes |
| `vanilla` | LiMnNiO3 | 8 | Li2Mn2O3 | 0.079782 | Yes |
| `vanilla` | Li2MnNiO3 | 8 | Li2Mn2O3 | 0.089627 | Yes |
| `vanilla` | Li4Mn3O5 | 0 | Li4Mn3O5 | 0.089890 | Yes |
| `vanilla` | Li4Mn3O5 | 4 | Li4Mn3O5 | 0.090108 | Yes |
| `vanilla` | Li4Mn3O5 | 6 | Li4Mn3O5 | 0.090660 | Yes |
| `vanilla` | LiMnNiO3 | 7 | Li2Mn2O3 | 0.094956 | Yes |
| `kv_needed` | Li4Mn3O5 | 4 | Li4Mn3O5 | 0.040867 | Yes |
| `kv_needed` | Li4Mn3O5 | 2 | Li4Mn3O5 | 0.061177 | Yes |
| `kv_needed` | Li2MnNiO3 | 6 | Li2Mn2O3 | 0.067196 | Yes |
| `kv_needed` | Li2Mn2O3 | 9 | Li2Mn2O3 | 0.067605 | Yes |
| `kv_needed` | Li2MnNiO3 | 0 | Li2Mn2O3 | 0.067783 | Yes |
| `kv_needed` | Li4Mn3O5 | 0 | Li4Mn3O5 | 0.076864 | Yes |
| `kv_needed` | Li2MnNiO3 | 4 | Li2Mn2O3 | 0.082320 | Yes |
| `kv_needed` | Li4Mn3O5 | 6 | Li4Mn3O5 | 0.090152 | Yes |
| `kv_needed` | Li2MnNiO3 | 7 | Li2Mn2O3 | 0.094630 | Yes |
| `kv_all` | LiMn2NiO5 | 7 | Mn2Ni5 | 0.031707 | No |
| `kv_all` | Li2Mn3NiO6 | 6 | Li2Mn3Ni5 | 0.057040 | No |
| `kv_all` | Li2Mn3NiO6 | 8 | Li2Mn3Ni5 | 0.057094 | No |
| `kv_all` | Li4Mn3O5 | 1 | Li4Mn3O5 | 0.062137 | Yes |
| `kv_all` | Li2Mn2O3 | 4 | Li2Mn2O3 | 0.067664 | Yes |
| `kv_all` | Li2Mn2O3 | 6 | Li2Mn2O3 | 0.067817 | Yes |
| `kv_all` | Li2Mn3NiO6 | 0 | Li2Mn3Ni5 | 0.083279 | No |
| `kv_all` | Li2MnNiO3 | 7 | Li2Mn2O3 | 0.086534 | Yes |
| `kv_all` | LiMnNiO3 | 8 | Li2Mn2O3 | 0.089191 | Yes |
| `kv_all` | Li4Mn3O5 | 9 | Li4Mn3O5 | 0.090922 | Yes |
| `kv_all` | Li2MnNiO3 | 5 | Li2Mn2O3 | 0.091138 | Yes |
| `kv_all` | Li2Mn3NiO6 | 4 | Li2Mn3Ni5 | 0.094551 | No |
| `kv_all` | LiMnNi3O5 | 3 | Li4Ni3 | 0.094614 | No |
| `kv_all` | Li2MnNiO3 | 6 | Li2Mn2O3 | 0.094997 | Yes |


## Appendix D. Where to find the main implementation work

| Workstream | Files / modules |
|---|---|
| KG extraction for k-Ont | `OnT/ont/data/extract_abox.py`, `extract_tbox.py`, `verbalize_abox.py`, `merge_abox.py`. |
| k-Ont training and probes | `OnT/ont/data/train_abox.py`, `smoke_one_material.py`, `smoke_twenty_materials.py`, `probe_numeric.py`, `plot_poincare.py`. |
| Ontology preparation fix | `OnT/ont/data/prepare.py`; safe negatives and real schema preparation. |
| HGT knowledge lookup | `CrystaLLM/crystallm/kg_context.py`; HGT source and training metadata remain in Git. |
| HGT-conditioned sampling/training | `CrystaLLM/bin/sample_with_kg.py`, `finetune_with_kg.py`, `compare_kg_ab.py`; KG attention support in `CrystaLLM/crystallm/_model.py`. |
| Cathode grounding and memory | `BattGPT-Generation/pipeline/stage_a0_flatten_imports.py`, `stage_a_grounding.py`, `stage_b_c_memory_bank.py`. |
| Cathode geometry and adapters | `BattGPT-Generation/models/ont_encoder.py`, `adapter.py`, `cross_attention.py`, `crystallm_adapter.py`. |
| Cathode training/generation/validation | `BattGPT-Generation/pipeline/stage_f_train.py`, `stage_g_generate.py`, `stage_h_validate.py`. |
| Direct injection | `BattGPT-Generation/experiments/direct_ont_injection/` with separate token, residual, K/V, extraction, and shared diagnostic modules. |
| Dataset growth and spinel checks | `BattGPT-Generation/scripts/expand_cathode_dataset.py`, `screen_spinels.py`, `fast_screen_spinels.py`, `diagnose_spinel.py`; scripts exist, but no separate full screening result was located. |
| Learned prefix | `ont_prefix/prefix.py`, `train_prefix.py`, `evaluate.py`, `families.py`, `label_mp20.py`, `export_class_vectors.py`, `data.py`. |
| Archive analysis | `analyze_evaluate_results.py`, `evaluate_results_extracted.csv`, `EVALUATE_RESULTS_SUMMARY.md`. |

The project also includes tests for ontology import/catalog resolution, grounding determinism, memory distinctiveness, geometry stability, zero-gate behavior, family classification, validation, and generation guardrails. Their existence documents engineering coverage; only the specific artifact checks described in Section 16 were rerun for this report.
