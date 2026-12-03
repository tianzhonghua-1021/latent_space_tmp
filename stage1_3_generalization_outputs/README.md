# EA transfer validation

The Stage 1.2 checkpoint was trained on Cp, Cv, Rg, density, refractive index,
and Tg. EA was not a pretraining target. This evaluation used 5,854 valid EA
rows from `Datasets/task4_architecture_transfer/legacy_train.csv`; one invalid
SMILES was excluded. Inputs used `[ARCH_UNKNOWN]` and `[RATIO_UNKNOWN]` because
this EA file does not supply architecture or composition. No input was truncated.

All reported results below were produced in the server's `polybench26_gpu`
environment. The five outer folds group canonical SMILES. For fine-tuning,
an inner grouped split chooses the best epoch without consulting the outer test
fold. Each fine-tuned model sees about 4,098 EA training rows and 584 validation
rows. The matched Morgan RF uses the identical training and test rows.

| Evaluation | Five-fold mean R² | Five-fold mean RMSE (eV) |
| --- | ---: | ---: |
| Frozen pretrained CLS + Ridge | 0.6732 | 0.3949 |
| Frozen pretrained mean pooling + Ridge | 0.7437 | 0.3498 |
| Frozen random encoder CLS + Ridge | 0.7091 | 0.3725 |
| Morgan RF, frozen-probe protocol | 0.9018 | 0.2162 |
| Fine-tuned pretrained Transformer | 0.8945 | 0.2244 |
| Same Transformer trained from scratch | 0.8820 | 0.2373 |
| Morgan RF, matched fine-tuning folds | 0.8949 | 0.2237 |

Pretrained fine-tuning beat scratch in four of five folds. The mean R² gain was
0.0124. Its average was effectively tied with the matched Morgan RF. Frozen
mean pooling improved over the random encoder but remained below the RF.

Source files: `ea_transfer.json`, `ea_finetune_fold0.json` through
`ea_finetune_fold4.json`, and `ea_rf_matched.json`. The scripts in the project
root are `1_3_ea_transfer.py`, `1_3_ea_finetune.py`, and
`1_3_ea_rf_match.py`.

This tests transfer to a new property under grouped cross-validation. It does
not test transfer to held-out polymer architectures or a separate data source.
