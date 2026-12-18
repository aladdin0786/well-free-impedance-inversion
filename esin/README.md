# Analysis notes

## Public checks

The files under `results/` include synthetic scores and a single synthetic illustration. They contain no observed seismic time series. The public workflow was tested with Python 3.12.16 and the versions in requirements.txt.

| Manuscript item | Inputs | What the public checks do |
| --- | --- | --- |
| Table 1 | Generator settings in the paper and analysis code | Parameter definitions only |
| Table 2, Fig. 2 | revision_E1_generator.csv, comparison.csv | Check the archived TCN score columns and replot the phase sweep. The classical columns were calculated on regenerated inputs. |
| Table 3 | revision_E4_trainsize.csv | Check the update counts for batches of 32 and ten epochs. |
| Table 4 | profiles.csv, benchmark.csv | Recalculate means and every paired 95% percentile interval. Rows are the original test order. Use seed 81263 and 2,000 resamples of 300 whole profiles. |
| Fig. 3 | example.csv | Plot the first synthetic profile. Each of the four curves is independently standardised. |
| Table 5, Fig. 4 | factorial.csv, alignment.csv | Check reported differences and interval ordering. Plot the stored estimates and limits. Per-profile factorial results are unavailable here. |
| Table 6 | controls.csv | Check arithmetic and interval ordering for the additional joint-model tests. Nominal controls repeat across groups by design. |
| Table 7, Figs. 1, 5 and 6 | Restricted inputs | The public workflow excludes field reconstruction and section plots. |
| Table 8 | compact.csv, compact_summary.csv | Recalculate means and sample SDs for synthetic scores across seeds 7, 17 and 27. Field-fit columns are excluded. |

`full_log.csv` records comparison with unfiltered log impedance. `tune.csv` records sparse-deconvolution tuning on a distinct 100-profile population. `gradcheck.csv` contains finite-difference checks of the compact reconstruction gradients.

## Restricted analysis

Only investigators who have authorised access to the original research archive can run this workflow. Leave private inputs and all generated outputs outside the repository. The runner verifies the exact input hashes in analysis/inputs.sha256 and stops on differences. The output path must be new.

```bash
python esin/analysis/run.py /path/to/researchpaper /path/to/new_private_results
```

The archive must contain the original four SEG-Y files and the outputs_inv directory with the joint checkpoint, synthetic training archive, saved sections and prior summaries named in the manifest. The reader is specific to that checkpoint. Substituting a different checkpoint invalidates the comparison.

- audit.py runs inference for B, compares the saved sections, calculates alternative estimates, and evaluates the new test and tuning populations. controls.py reconstructs the phase, noise, geology and gain checks. alignment.py changes the interface indexing. bandcheck.py applies the output filter.
- comparators.py reconstructs A inputs for comparison with the archived scores. The runner does not retrain A. Legacy E2 and E3 results were excluded because their field crop provenance was unresolved.
- compact.py trains the models for C and checks the reconstruction gradient. summary.py aggregates results. figures.py and field_panels.py draw the manuscript plots.
- retrain_A.py is an optional, separate PyTorch script for investigators with the original inv_common.py and training files. It requires all four lines and saves fresh checkpoints with crop provenance. It was syntax-checked only and supplied none of the reported scores. The public requirements file excludes PyTorch.

The three training seeds quantify variation from initialisation and batch order within C. Bootstrap intervals in B describe profile sampling conditional on a single fitted model. Neither assesses error against measured field impedance.
