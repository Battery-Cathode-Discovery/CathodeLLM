CrystaLLM-pi cathode fine-tuning: MatterSim results of the evaluation generations

mattersim_relaxed_cifs/<folder>/  MatterSim-relaxed structure (mattergen-evaluate) of every valid generation
generated_cifs/<folder>/          the same structures as generated, before relaxation
  folder: po.<run>    property-only prompt (three property values, no formula)
          fm.<run>    formula prompt (held-out formula)
          disc.prefix_42  discovery generation at one target
          tgt         the real Energy-GNoME CIFs of the requested held-out targets
  run:    base_<seed>, domain_<seed>, prefix_<seed>_right, prefix_<seed>_shuffled

results/
  sun_crystallm.csv     one row per structure: case, requested and fed properties, MatterSim E_hull,
                        stable / novel / sun / sun_0 / sun_strict flags
  sun_summary.csv       S.U.N. funnel per prompt mode and model (S: E_hull <= 0.1 eV/atom)
  ehull_merged.csv      staging index joined with the MatterSim results
  ehull_by_ion.csv      E_hull conditioning statistics per working ion
  mattersim_oxi_hull.csv  raw pipeline output (E_hull, novelty, BVS oxidation states)
  staging_index.csv     which structures were sent to MatterSim; hull_reference = False means an
                        element outside MatterGen's hull reference (Tc, Pm, Z >= 84, noble gases)
  structural_summary.json, capacity_*.csv   evaluate.py structural metrics and the capacity check
