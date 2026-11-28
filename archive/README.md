# archive/

Code and documents that are **not part of the current pipeline**, kept for the record. Nothing here is
maintained, and much of it will not run from its new location, because it imports modules that were
also archived or computes paths relative to its old place. To run anything in here exactly as it was:

```bash
git checkout pre-handover-reorg      # the flow-response state before the 2026-11-28 reorganisation
```

| folder | what |
|---|---|
| `analysis/tracker`, `analysis/calo` | one-off diagnostics and probes. Their findings are recorded in experiment-memory or the findings docs (column "recorded in"). |
| `superseded/` | earlier pipelines and model versions, replaced by what is in `scripts/` now |
| `dead/` | broken or scratch code. **Several of these join source tables by row index** (the event-join bug), so their outputs are wrong. |
| `jobs/` | Slurm jobs for all of the above, and for finished calo-v1 and tracker-v1 experiments. Unchanged, so they still `cd /home/lv7805/genpu` and use the old `scripts/` paths. |
| `src/genpu/` | the stage-2 diffusion model family (`models/stage2.py`, `diffusion.py`, …), `dataset.py` and tracker v2 (`tracker_state_ar.py`) |
| `docs/` | superseded plans: the April plan, the tracker v2 design and implementation notes, the calo↔tracker coupling plan |

## Old path → new path

Experiment-memory entries and older notes cite the old paths. Live files moved too; they are included
so that every old path resolves.

### archive/analysis/tracker

| old | new | recorded in |
|---|---|---|
| `scripts/check_singlehit_vertex.py` | `archive/analysis/tracker/check_singlehit_vertex.py` | TRACKER_GATE_FINDINGS.md "tried" (single-hit placement) |
| `scripts/check_surface_granularity.py` | `archive/analysis/tracker/check_surface_granularity.py` | TRACKER_GATE_FINDINGS.md "Pre-build tests" |
| `scripts/dup_layer_check.py` | `archive/analysis/tracker/dup_layer_check.py` | archive/docs/tracker_v2_design.md:67 |
| `scripts/helix_prebuild.py` | `archive/analysis/tracker/helix_prebuild.py` | EM/2026-08-10-helix-anchor-prebuild |
| `scripts/tracker_compare_plots.py` | `archive/analysis/tracker/tracker_compare_plots.py` | EM/2026-08-06 (v1 vs v3 plots) |
| `scripts/tracker_corr_diag.py` | `archive/analysis/tracker/tracker_corr_diag.py` | archive/docs/tracker_v2_design.md:9 |
| `scripts/tracker_correct_analysis.py` | `archive/analysis/tracker/tracker_correct_analysis.py` | July stage2-correct redo (no entry; inferred) |
| `scripts/tracker_dup_investigate.py` | `archive/analysis/tracker/tracker_dup_investigate.py` | archive/docs/tracker_v2_design.md:67 |
| `scripts/tracker_gate_diagnose.py` | `archive/analysis/tracker/tracker_gate_diagnose.py` | TRACKER_GATE_FINDINGS.md "What actually distinguishes" |
| `scripts/tracker_hybrid_gate.py` | `archive/analysis/tracker/tracker_hybrid_gate.py` | TRACKER_GATE_FINDINGS.md "tried" (single-hit placement) |
| `scripts/tracker_material_correct.py` | `archive/analysis/tracker/tracker_material_correct.py` | July stage2-correct redo (no entry; inferred) |
| `scripts/tracker_quant_diag.py` | `archive/analysis/tracker/tracker_quant_diag.py` | archive/docs/tracker_v2_design.md:67 |
| `scripts/tracker_resid_diagnose.py` | `archive/analysis/tracker/tracker_resid_diagnose.py` | TRACKER_GATE_FINDINGS.md "Root mechanism" (inferred) |
| `scripts/tracker_singlehit_char.py` | `archive/analysis/tracker/tracker_singlehit_char.py` | TRACKER_GATE_FINDINGS.md "tried" (single-hit placement) |
| `scripts/tracker_smear_check.py` | `archive/analysis/tracker/tracker_smear_check.py` | TRACKER_GATE_FINDINGS.md "Smearing check" |
| `scripts/tracker_step0_check.py` | `archive/analysis/tracker/tracker_step0_check.py` | TRACKER_GATE_FINDINGS.md seed analysis (inferred) |
| `scripts/tracker_surface_prebuild.py` | `archive/analysis/tracker/tracker_surface_prebuild.py` | TRACKER_GATE_FINDINGS.md "Pre-build tests" |
| `scripts/tracker_temp_sweep.py` | `archive/analysis/tracker/tracker_temp_sweep.py` | TRACKER_GATE_FINDINGS.md "tried" (temperature) |
| `scripts/tracker_track_diagnostic.py` | `archive/analysis/tracker/tracker_track_diagnostic.py` | archive/docs/tracker_v2_design.md:9 |

### archive/analysis/calo

| old | new | recorded in |
|---|---|---|
| `scripts/calo_3d_structure.py` | `archive/analysis/calo/calo_3d_structure.py` | EM/2026-08-24-calo-3d-structure-mapped |
| `scripts/calo_cell_grid.py` | `archive/analysis/calo/calo_cell_grid.py` | EM/2026-08-24-calo-is-2D-contrary-to-plan; 2026-09-15 grid entries |
| `scripts/calo_cell_sharing.py` | `archive/analysis/calo/calo_cell_sharing.py` | EM/2026-08-24-calo-cell-sharing-corrects-j3a |
| `scripts/calo_core_diag.py` | `archive/analysis/calo/calo_core_diag.py` | EM/2026-08-14-phase1…; 2026-08-24-phase1-headline-carried-by-fragments |
| `scripts/calo_curler_track_probe.py` | `archive/analysis/calo/calo_curler_track_probe.py` | EM/2026-08-16-curler…; 2026-08-24-q3-clean |
| `scripts/calo_energy_diag.py` | `archive/analysis/calo/calo_energy_diag.py` | EM/2026-08-13-calo-species-census-and-energy-audit |
| `scripts/calo_floor_contrib_vs_cell.py` | `archive/analysis/calo/calo_floor_contrib_vs_cell.py` | EM/2026-08-24-gate-features-are-partition-dependent |
| `scripts/calo_floor_dispersion.py` | `archive/analysis/calo/calo_floor_dispersion.py` | EM/2026-08-16-floor-iid…, floor-n-buckets; 2026-08-24-floor-band |
| `scripts/calo_helix_core_probe.py` | `archive/analysis/calo/calo_helix_core_probe.py` | EM/2026-08-13-phase0…; 2026-08-14-helix-endcap-sign-bug |
| `scripts/calo_incidence_probe.py` | `archive/analysis/calo/calo_incidence_probe.py` | STATUS.md open threads (AUC 0.897); superseded by spikes/incidence |
| `scripts/calo_partition_scale.py` | `archive/analysis/calo/calo_partition_scale.py` | not found by name in any entry (context: EM/2026-08-27, jobs calo_partition_scale) |
| `scripts/calo_reattribution_probe.py` | `archive/analysis/calo/calo_reattribution_probe.py` | EM/2026-08-24-turning-branch-contamination |
| `scripts/calo_section_split.py` | `archive/analysis/calo/calo_section_split.py` | EM/2026-08-27-calo-ecal-hcal-step… |
| `scripts/calo_species_census.py` | `archive/analysis/calo/calo_species_census.py` | EM/2026-08-13-calo-species-census-and-energy-audit |
| `scripts/calo_turning_branch_census.py` | `archive/analysis/calo/calo_turning_branch_census.py` | EM/2026-08-24-turning-branch-contamination |
| `scripts/subsystem_visibility.py` | `archive/analysis/calo/subsystem_visibility.py` | EM/2026-08-24-subsystem-visibility-census |

### archive/superseded

| old | new | why |
|---|---|---|
| `notebooks/phase0_exploration.ipynb` | `archive/superseded/phase0_exploration.ipynb` | April exploration; superseded by PIPELINE.md |
| `preprocessing_params.json` | `archive/superseded/preprocessing_params.json` |  |
| `scripts/analyze_hit_sources.py` | `archive/superseded/analyze_hit_sources.py` | stale "vr>20 mm" secondary test; see build_cascade_graph numbers |
| `scripts/analyze_preprocessing_params.py` | `archive/superseded/analyze_preprocessing_params.py` | stage-2 padding params; nothing reads the output |
| `scripts/build_calo_slice.py` | `archive/superseded/build_calo_slice.py` | replaced by scripts/data/build_calo_slice_v2.py (re-attribution + depth) |
| `scripts/calo_event_gate.py` | `archive/superseded/calo_event_gate.py` | replaced by calo_metrics / calo_gate_diagnose |
| `scripts/calo_peak_decomp.py` | `archive/superseded/calo_peak_decomp.py` | July 2-D era |
| `scripts/calo_shower_diagnostic.py` | `archive/superseded/calo_shower_diagnostic.py` | July 2-D era |
| `scripts/calo_shower_plots.py` | `archive/superseded/calo_shower_plots.py` | replaced by calo_metrics --plots |
| `scripts/eval_calo_flow.py` | `archive/superseded/eval_calo_flow.py` | replaced by scripts/calo/calo_metrics.py |
| `scripts/eval_stage2.py` | `archive/superseded/eval_stage2.py` | April diffusion baseline |
| `scripts/eval_tracker.py` | `archive/superseded/eval_tracker.py` | replaced by honest gates |
| `scripts/phase0_exploration.py` | `archive/superseded/phase0_exploration.py` | April exploration; superseded by PIPELINE.md |
| `scripts/submit_analyze_params.slurm` | `archive/superseded/submit_analyze_params.slurm` |  |
| `scripts/submit_eval_stage2.slurm` | `archive/superseded/submit_eval_stage2.slurm` |  |
| `scripts/submit_train_calo_flow.slurm` | `archive/superseded/submit_train_calo_flow.slurm` |  |
| `scripts/submit_train_stage2.slurm` | `archive/superseded/submit_train_stage2.slurm` |  |
| `scripts/submit_train_tracker.slurm` | `archive/superseded/submit_train_tracker.slurm` |  |
| `scripts/tracker_event_gate.py` | `archive/superseded/tracker_event_gate.py` | replaced by honest gates |
| `scripts/tracker_track_plots.py` | `archive/superseded/tracker_track_plots.py` | replaced by scripts/tracker/tracker_track_plots_v3.py |
| `scripts/tracker_v2_eval.py` | `archive/superseded/tracker_v2_eval.py` | tracker v2, superseded by v3 |
| `scripts/train_stage2.py` | `archive/superseded/train_stage2.py` | April diffusion baseline |
| `scripts/train_tracker_v2.py` | `archive/superseded/train_tracker_v2.py` | tracker v2, superseded by v3 |

### archive/dead

| old | new | why |
|---|---|---|
| `scripts/analyze_decays.py` | `archive/dead/analyze_decays.py` | "has a parent" test is always true; its 91.6%/8.4% numbers are wrong |
| `scripts/build_count_slice.py` | `archive/dead/build_count_slice.py` | ROW-INDEX JOIN BUG; use scripts/data/build_count_slice_stage2.py |
| `scripts/build_tracker_slice_v2.py` | `archive/dead/build_tracker_slice_v2.py` | ROW-INDEX JOIN BUG (made v2_pion.npz) |
| `scripts/debug_cross_table_check.py` | `archive/dead/debug_cross_table_check.py` | April one-off (finding: join by event_id) |
| `scripts/debug_event_alignment.py` | `archive/dead/debug_event_alignment.py` | April one-off |
| `scripts/debug_hit_fractions.py` | `archive/dead/debug_hit_fractions.py` | April one-off |
| `scripts/export_to_parquet.py` | `archive/dead/export_to_parquet.py` | writes a path that does not exist |
| `scripts/run_env.sh` | `archive/dead/run_env.sh` |  |
| `scripts/submit_preprocess.slurm` | `archive/dead/submit_preprocess.slurm` |  |
| `scripts/test_preprocessing.py` | `archive/dead/test_preprocessing.py` | April one-off |
| `scripts/tracker_d0_test.py` | `archive/dead/tracker_d0_test.py` | ROW-INDEX JOIN BUG |
| `scripts/tracker_length_diag.py` | `archive/dead/tracker_length_diag.py` | reads row-joined v2_pion.npz |
| `scripts/tracker_material_deep.py` | `archive/dead/tracker_material_deep.py` | ROW-INDEX JOIN BUG |
| `scripts/tracker_material_diag.py` | `archive/dead/tracker_material_diag.py` | reads row-joined v2_pion.npz |
| `scripts/tracker_primary_range.py` | `archive/dead/tracker_primary_range.py` | reads row-joined v2_pion.npz |

### archive/src

| old | new |
|---|---|
| `src/genpu/dataset.py` | `archive/src/genpu/dataset.py` |
| `src/genpu/models/diffusion.py` | `archive/src/genpu/models/diffusion.py` |
| `src/genpu/models/hit_count_head.py` | `archive/src/genpu/models/hit_count_head.py` |
| `src/genpu/models/hit_denoiser.py` | `archive/src/genpu/models/hit_denoiser.py` |
| `src/genpu/models/particle_encoder.py` | `archive/src/genpu/models/particle_encoder.py` |
| `src/genpu/models/stage2.py` | `archive/src/genpu/models/stage2.py` |
| `src/genpu/models/tracker_state_ar.py` | `archive/src/genpu/models/tracker_state_ar.py` |

### archive/docs

| old | new |
|---|---|
| `calo_tracker_coupling_plan.md` | `archive/docs/calo_tracker_coupling_plan.md` |
| `pileup_generation_plan.md` | `archive/docs/pileup_generation_plan.md` |
| `tracker_v2_design.md` | `archive/docs/tracker_v2_design.md` |
| `tracker_v2_impl.md` | `archive/docs/tracker_v2_impl.md` |

### archive/jobs

| old | new |
|---|---|
| `jobs/baseline_v1_pion.sh` | `archive/jobs/baseline_v1_pion.sh` |
| `jobs/build_calo_multispecies.sh` | `archive/jobs/build_calo_multispecies.sh` |
| `jobs/build_pion_calo_slice.sh` | `archive/jobs/build_pion_calo_slice.sh` |
| `jobs/calo_3d_structure.sh` | `archive/jobs/calo_3d_structure.sh` |
| `jobs/calo_anchor_auto_slice.sh` | `archive/jobs/calo_anchor_auto_slice.sh` |
| `jobs/calo_anchor_auto_train.sh` | `archive/jobs/calo_anchor_auto_train.sh` |
| `jobs/calo_anchor_cond.sh` | `archive/jobs/calo_anchor_cond.sh` |
| `jobs/calo_anchor_cond_septrunk.sh` | `archive/jobs/calo_anchor_cond_septrunk.sh` |
| `jobs/calo_anchor_electron_slice.sh` | `archive/jobs/calo_anchor_electron_slice.sh` |
| `jobs/calo_anchor_pion_slice.sh` | `archive/jobs/calo_anchor_pion_slice.sh` |
| `jobs/calo_anchor_train.sh` | `archive/jobs/calo_anchor_train.sh` |
| `jobs/calo_cap_and_grid.sh` | `archive/jobs/calo_cap_and_grid.sh` |
| `jobs/calo_cell_grid.sh` | `archive/jobs/calo_cell_grid.sh` |
| `jobs/calo_cell_sharing.sh` | `archive/jobs/calo_cell_sharing.sh` |
| `jobs/calo_clamp_only.sh` | `archive/jobs/calo_clamp_only.sh` |
| `jobs/calo_coherence.sh` | `archive/jobs/calo_coherence.sh` |
| `jobs/calo_cooccupancy.sh` | `archive/jobs/calo_cooccupancy.sh` |
| `jobs/calo_core_born_audit.sh` | `archive/jobs/calo_core_born_audit.sh` |
| `jobs/calo_ctx_norm.sh` | `archive/jobs/calo_ctx_norm.sh` |
| `jobs/calo_curler_rerun_fixedr.sh` | `archive/jobs/calo_curler_rerun_fixedr.sh` |
| `jobs/calo_curler_track_probe.sh` | `archive/jobs/calo_curler_track_probe.sh` |
| `jobs/calo_depth_smoke.sh` | `archive/jobs/calo_depth_smoke.sh` |
| `jobs/calo_efix_photon_ab.sh` | `archive/jobs/calo_efix_photon_ab.sh` |
| `jobs/calo_electron_capacity.sh` | `archive/jobs/calo_electron_capacity.sh` |
| `jobs/calo_energy_fix_photon.sh` | `archive/jobs/calo_energy_fix_photon.sh` |
| `jobs/calo_energy_fix_pion.sh` | `archive/jobs/calo_energy_fix_pion.sh` |
| `jobs/calo_energy_logn.sh` | `archive/jobs/calo_energy_logn.sh` |
| `jobs/calo_energy_logn_full.sh` | `archive/jobs/calo_energy_logn_full.sh` |
| `jobs/calo_energypos_eval.sh` | `archive/jobs/calo_energypos_eval.sh` |
| `jobs/calo_energypos_train.sh` | `archive/jobs/calo_energypos_train.sh` |
| `jobs/calo_epos_coupling_ab.sh` | `archive/jobs/calo_epos_coupling_ab.sh` |
| `jobs/calo_final_bounds.sh` | `archive/jobs/calo_final_bounds.sh` |
| `jobs/calo_floor_components.sh` | `archive/jobs/calo_floor_components.sh` |
| `jobs/calo_floor_contrib_vs_cell.sh` | `archive/jobs/calo_floor_contrib_vs_cell.sh` |
| `jobs/calo_floor_dispersion.sh` | `archive/jobs/calo_floor_dispersion.sh` |
| `jobs/calo_floor_nbuckets.sh` | `archive/jobs/calo_floor_nbuckets.sh` |
| `jobs/calo_gate_attribution.sh` | `archive/jobs/calo_gate_attribution.sh` |
| `jobs/calo_gate_diagnose.sh` | `archive/jobs/calo_gate_diagnose.sh` |
| `jobs/calo_grid_v2.sh` | `archive/jobs/calo_grid_v2.sh` |
| `jobs/calo_grid_v3.sh` | `archive/jobs/calo_grid_v3.sh` |
| `jobs/calo_layer_probe.sh` | `archive/jobs/calo_layer_probe.sh` |
| `jobs/calo_layer_probe2.sh` | `archive/jobs/calo_layer_probe2.sh` |
| `jobs/calo_metrics.sh` | `archive/jobs/calo_metrics.sh` |
| `jobs/calo_metrics_pion.sh` | `archive/jobs/calo_metrics_pion.sh` |
| `jobs/calo_ms_perclass_bounds.sh` | `archive/jobs/calo_ms_perclass_bounds.sh` |
| `jobs/calo_multispecies_metrics2.sh` | `archive/jobs/calo_multispecies_metrics2.sh` |
| `jobs/calo_noatom_smoke.sh` | `archive/jobs/calo_noatom_smoke.sh` |
| `jobs/calo_partition_ab.sh` | `archive/jobs/calo_partition_ab.sh` |
| `jobs/calo_partition_scale.sh` | `archive/jobs/calo_partition_scale.sh` |
| `jobs/calo_pos_smoke.sh` | `archive/jobs/calo_pos_smoke.sh` |
| `jobs/calo_q3_clean.sh` | `archive/jobs/calo_q3_clean.sh` |
| `jobs/calo_reattribution_probe.sh` | `archive/jobs/calo_reattribution_probe.sh` |
| `jobs/calo_section_split.sh` | `archive/jobs/calo_section_split.sh` |
| `jobs/calo_sep_photon_steps.sh` | `archive/jobs/calo_sep_photon_steps.sh` |
| `jobs/calo_sep_trunks_electron.sh` | `archive/jobs/calo_sep_trunks_electron.sh` |
| `jobs/calo_sep_trunks_photon_pion.sh` | `archive/jobs/calo_sep_trunks_photon_pion.sh` |
| `jobs/calo_slice_v2_build.sh` | `archive/jobs/calo_slice_v2_build.sh` |
| `jobs/calo_slice_v2_census.sh` | `archive/jobs/calo_slice_v2_census.sh` |
| `jobs/calo_slice_v2_smoke.sh` | `archive/jobs/calo_slice_v2_smoke.sh` |
| `jobs/calo_snap_gate.sh` | `archive/jobs/calo_snap_gate.sh` |
| `jobs/calo_turning_census.sh` | `archive/jobs/calo_turning_census.sh` |
| `jobs/calo_v2_eval.sh` | `archive/jobs/calo_v2_eval.sh` |
| `jobs/calo_v2_section_smoke2.sh` | `archive/jobs/calo_v2_section_smoke2.sh` |
| `jobs/calo_v2_train_eval.sh` | `archive/jobs/calo_v2_train_eval.sh` |
| `jobs/calo_v2_train_smoke.sh` | `archive/jobs/calo_v2_train_smoke.sh` |
| `jobs/calo_width_gate_baselines.sh` | `archive/jobs/calo_width_gate_baselines.sh` |
| `jobs/calo_width_norm_electron.sh` | `archive/jobs/calo_width_norm_electron.sh` |
| `jobs/calo_width_norm_pion.sh` | `archive/jobs/calo_width_norm_pion.sh` |
| `jobs/cascade_graph_smoke.sh` | `archive/jobs/cascade_graph_smoke.sh` |
| `jobs/compare_plots.sh` | `archive/jobs/compare_plots.sh` |
| `jobs/diag_calo.sh` | `archive/jobs/diag_calo.sh` |
| `jobs/gate_truthcount.sh` | `archive/jobs/gate_truthcount.sh` |
| `jobs/gate_v3_only.sh` | `archive/jobs/gate_v3_only.sh` |
| `jobs/gate_v3_vs_v1.sh` | `archive/jobs/gate_v3_vs_v1.sh` |
| `jobs/train_calo_multispecies.sh` | `archive/jobs/train_calo_multispecies.sh` |
| `jobs/train_pion_calo.sh` | `archive/jobs/train_pion_calo.sh` |

### Live files (moved into subfolders, still maintained)

| old | new |
|---|---|
| `jobs/build_helix_pion_slice.sh` | `jobs/spikes/build_helix_pion_slice.sh` |
| `jobs/build_multispecies_slice.sh` | `jobs/data/build_multispecies_slice.sh` |
| `jobs/build_surface_slice.sh` | `jobs/data/build_surface_slice.sh` |
| `jobs/calo_aprime_eval.sh` | `jobs/calo/calo_aprime_eval.sh` |
| `jobs/calo_aprime_nosnap.sh` | `jobs/calo/calo_aprime_nosnap.sh` |
| `jobs/calo_aprime_resolve.sh` | `jobs/calo/calo_aprime_resolve.sh` |
| `jobs/calo_aprime_train.sh` | `jobs/calo/calo_aprime_train.sh` |
| `jobs/calo_depth.sh` | `jobs/data/calo_depth.sh` |
| `jobs/calo_epos_coupling.sh` | `jobs/calo/calo_epos_coupling.sh` |
| `jobs/calo_ms_v2_build.sh` | `jobs/data/calo_ms_v2_build.sh` |
| `jobs/calo_ms_v2_eval_core.sh` | `jobs/calo/calo_ms_v2_eval_core.sh` |
| `jobs/calo_ms_v2_eval_species.sh` | `jobs/calo/calo_ms_v2_eval_species.sh` |
| `jobs/calo_ms_v2_train.sh` | `jobs/calo/calo_ms_v2_train.sh` |
| `jobs/calo_v2_section_build.sh` | `jobs/data/calo_v2_section_build.sh` |
| `jobs/cascade_depth_char.sh` | `jobs/spikes/cascade_depth_char.sh` |
| `jobs/cascade_depth_evr.sh` | `jobs/spikes/cascade_depth_evr.sh` |
| `jobs/cascade_graph.sh` | `jobs/data/cascade_graph.sh` |
| `jobs/eval_helix_v4.sh` | `jobs/spikes/eval_helix_v4.sh` |
| `jobs/gate_honest_fixed.sh` | `jobs/tracker/gate_honest_fixed.sh` |
| `jobs/gate_ms_honest.sh` | `jobs/tracker/gate_ms_honest.sh` |
| `jobs/incidence_head.sh` | `jobs/spikes/incidence_head.sh` |
| `jobs/plots_calo_tracker.sh` | `jobs/calo/plots_calo_tracker.sh` |
| `jobs/preprocess_heldout.sh` | `jobs/data/preprocess_heldout.sh` |
| `jobs/probe_and_stdplots.sh` | `jobs/tracker/probe_and_stdplots.sh` |
| `jobs/teacherforce_test.sh` | `jobs/tracker/teacherforce_test.sh` |
| `jobs/tracker_metrics.sh` | `jobs/tracker/tracker_metrics.sh` |
| `jobs/train_helix_pion_v4.sh` | `jobs/spikes/train_helix_pion_v4.sh` |
| `jobs/train_ms_v3_ss.sh` | `jobs/tracker/train_ms_v3_ss.sh` |
| `jobs/train_surface_v3.sh` | `jobs/tracker/train_surface_v3.sh` |
| `jobs/train_surface_v3_ss.sh` | `jobs/tracker/train_surface_v3_ss.sh` |
| `jobs/v4_coherence.sh` | `jobs/spikes/v4_coherence.sh` |
| `jobs/verify_and_plots.sh` | `jobs/tracker/verify_and_plots.sh` |
| `scripts/analyze_conversions.py` | `scripts/spikes/cascade/analyze_conversions.py` |
| `scripts/analyze_nuclear.py` | `scripts/spikes/cascade/analyze_nuclear.py` |
| `scripts/build_calo_depth.py` | `scripts/data/build_calo_depth.py` |
| `scripts/build_calo_geometry.py` | `scripts/data/build_calo_geometry.py` |
| `scripts/build_calo_slice_v2.py` | `scripts/data/build_calo_slice_v2.py` |
| `scripts/build_cascade_graph.py` | `scripts/data/build_cascade_graph.py` |
| `scripts/build_conversion_loop_slice.py` | `scripts/spikes/cascade/build_conversion_loop_slice.py` |
| `scripts/build_conversion_slice.py` | `scripts/spikes/cascade/build_conversion_slice.py` |
| `scripts/build_count_slice_stage2.py` | `scripts/data/build_count_slice_stage2.py` |
| `scripts/build_module_geometry.py` | `scripts/data/build_module_geometry.py` |
| `scripts/build_nuclear_slice.py` | `scripts/spikes/cascade/build_nuclear_slice.py` |
| `scripts/build_tracker_helix_slice.py` | `scripts/spikes/helix_v4/build_tracker_helix_slice.py` |
| `scripts/build_tracker_slice.py` | `scripts/baselines/tracker_v1/build_tracker_slice.py` |
| `scripts/build_tracker_surface_slice.py` | `scripts/data/build_tracker_surface_slice.py` |
| `scripts/calo_cell_cooccupancy.py` | `scripts/calo/calo_cell_cooccupancy.py` |
| `scripts/calo_cell_grid_derive.py` | `scripts/calo/calo_cell_grid_derive.py` |
| `scripts/calo_energy_position_coupling.py` | `scripts/calo/calo_energy_position_coupling.py` |
| `scripts/calo_gate_diagnose.py` | `scripts/calo/calo_gate_diagnose.py` |
| `scripts/calo_metrics.py` | `scripts/calo/calo_metrics.py` |
| `scripts/calo_shower_coherence.py` | `scripts/calo/calo_shower_coherence.py` |
| `scripts/cascade_depth_characterize.py` | `scripts/spikes/cascade/cascade_depth_characterize.py` |
| `scripts/cascade_depth_evr.py` | `scripts/spikes/cascade/cascade_depth_evr.py` |
| `scripts/conversion_spike.py` | `scripts/spikes/cascade/conversion_spike.py` |
| `scripts/count_dist_plot.py` | `scripts/tracker/count_dist_plot.py` |
| `scripts/count_head_experiment.py` | `scripts/tracker/count_head_experiment.py` |
| `scripts/nuclear_spike.py` | `scripts/spikes/cascade/nuclear_spike.py` |
| `scripts/preprocess_shard.py` | `scripts/data/preprocess_shard.py` |
| `scripts/test_tracker_module_ar.py` | `scripts/tracker/test_tracker_module_ar.py` |
| `scripts/tracker_cascade_loop.py` | `scripts/spikes/cascade/tracker_cascade_loop.py` |
| `scripts/tracker_honest_gate.py` | `scripts/baselines/tracker_v1/tracker_honest_gate.py` |
| `scripts/tracker_honest_gate_helix.py` | `scripts/spikes/helix_v4/tracker_honest_gate_helix.py` |
| `scripts/tracker_honest_gate_module.py` | `scripts/tracker/tracker_honest_gate_module.py` |
| `scripts/tracker_metrics.py` | `scripts/tracker/tracker_metrics.py` |
| `scripts/tracker_teacherforce_test.py` | `scripts/tracker/tracker_teacherforce_test.py` |
| `scripts/tracker_track_plots_v3.py` | `scripts/tracker/tracker_track_plots_v3.py` |
| `scripts/tracker_track_plots_v4.py` | `scripts/spikes/helix_v4/tracker_track_plots_v4.py` |
| `scripts/train_calo_flow.py` | `scripts/calo/train_calo_flow.py` |
| `scripts/train_incidence_head.py` | `scripts/spikes/incidence/train_incidence_head.py` |
| `scripts/train_tracker.py` | `scripts/baselines/tracker_v1/train_tracker.py` |
| `scripts/train_tracker_helix.py` | `scripts/spikes/helix_v4/train_tracker_helix.py` |
| `scripts/train_tracker_module.py` | `scripts/tracker/train_tracker_module.py` |
