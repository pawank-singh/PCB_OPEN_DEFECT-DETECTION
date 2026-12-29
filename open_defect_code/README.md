# Code for: Detecting open-circuit defects in real PCB images with a lightweight detector trained on domain-randomised synthetic layouts

All experiments in the paper were run with these scripts on 2 CPU cores, without a GPU.
Tested with Python 3.13, PyTorch 2.16 (CPU), NumPy 2.5, OpenCV 5.0, h5py 3.16, Matplotlib 3.x.

```
pip install -r requirements.txt
export OPEN_DEFECT_ROOT=/path/to/workdir      # default: the folder that contains open_defect_code/
```

## Data (not included)

| Dataset | Where to get it | Put it under `$OPEN_DEFECT_ROOT` |
|---|---|---|
| Synthetic open-circuit benchmark (opens1–5.h5) | https://www.samyzaf.com/ML/opens/opens.html | convert to `npz/opens1.npz … opens5.npz` |
| DeepPCB | https://github.com/tangsanli5201/DeepPCB | `real/DeepPCB/PCBData/` |
| PCB-Defect (CC BY 4.0) | https://doi.org/10.17632/vdj74sngvn.1 | `pcbdef/data/PCB_Defect/` |

## Folder `benchmark/`: audit of the synthetic benchmark and the 48×48 classifier

| Step | Command | Paper |
|---|---|---|
| 1. HDF5 → npz | `python convert.py opens1.h5 $OPEN_DEFECT_ROOT/npz/opens1.npz` (repeat for 1–5) | Data preparation |
| 2. Class distribution | `python explore.py` | Table 2, region counts |
| 3. Duplicate audit | `python dups.py` | 50% duplicates |
| 4. Deduplicated 8:1:1 split | `python split.py` | 193,709 / 24,213 / 24,215 |
| 5. Train U-Net read-out | `python train.py` | Table 6 |
| 6. Error and noise analysis | `python analyze.py` | Robustness text, Results |

`model.py` defines the 9-layer U-Net (425,345 parameters). `train.py` contains the label-consistent flip rule of Eq. (1).

## Folder `detector/`: heatmap detector, synthetic pre-training and real-image validation

| Step | Command | Paper |
|---|---|---|
| 1. Prepare DeepPCB (downscale ×0.5, binarise) | `python real.py` | Data preparation |
| 2. Prepare PCB-Defect (CIELAB a* + Otsu, width normalisation to 7 px) | `python pd_prep.py` | Data preparation |
| 3. Pre-train, domain-randomised | `python train_hm.py pre dr 1500 pre_dr` | Table 8, Model 2 |
| 4. Pre-train, plain synthetic | `python train_hm.py pre plain 1500 pre_plain` | Table 8, Model 1 |
| 5. Fine-tune (learning curve) | `python train_hm.py ft <n> <init> 800 <name> [seed]` | Fig. 4, Tables 7–8 |
| 6. Template-subtraction baseline | `python baseline_template.py` | Table 7 |
| 7. Evaluate all runs on DeepPCB | `python final_eval.py` | Tables 7–8, Fig. 3 |
| 8. Recall vs conductor width | `python width_recall.py` | Table 9 |
| 9. False-positive attribution and figure | `python err_fig.py` | Table 10, Fig. 5 |
| 10. Cross-dataset test on PCB-Defect | `python pd_eval.py pre_dr pre_plain ft_dr_1000 scratch_1000 ...` | Tables 11–12 |
| 11. PCB-Defect figure | `python pd_fig.py` | Fig. 6 |
| 12. Scaling ablation | `python norm_study2.py` | Table 13 |
| 13. Dataset figure | `python fig_data.py` | Fig. 2 |

Fine-tuning runs used in the paper (step 5), with `<init>` = `$OPEN_DEFECT_ROOT/real/runs/pre_dr.pt`, `.../pre_plain.pt` or `scratch`:

```
for n in 10 50 200 1000; do
  python train_hm.py ft $n $OPEN_DEFECT_ROOT/real/runs/pre_dr.pt 800 ft_dr_$n
  python train_hm.py ft $n scratch 800 scratch_$n
done
python train_hm.py ft 50 $OPEN_DEFECT_ROOT/real/runs/pre_plain.pt 800 ft_plain_50
# repeat subsets (seed 1 and 2 for 10 images, seed 1 for 50 images)
python train_hm.py ft 10 $OPEN_DEFECT_ROOT/real/runs/pre_dr.pt 800 ft_dr_10_s1 1
python train_hm.py ft 10 scratch 800 scratch_10_s1 1
python train_hm.py ft 10 $OPEN_DEFECT_ROOT/real/runs/pre_dr.pt 800 ft_dr_10_s2 2
python train_hm.py ft 10 scratch 800 scratch_10_s2 2
python train_hm.py ft 50 $OPEN_DEFECT_ROOT/real/runs/pre_dr.pt 800 ft_dr_50_s1 1
python train_hm.py ft 50 scratch 800 scratch_50_s1 1
```

Key modules: `common.py` (HeatNet, Gaussian targets with σ = 2, focal loss α = 2, β = 4, peak decoding, point-in-box matching, AP/F1/R@1FPI), `synth.py` (domain-randomised generator: scale, rotation, line width, edge roughness, pads, pours, bites, bridges, specks).

## Folder `results/`

Trained weights of the main models (`pre_dr.pt`, `pre_plain.pt`, `ft_dr_1000.pt`, `scratch_1000.pt`), training logs and the JSON results behind every table, so the tables can be checked without retraining. Pre-training takes about 40 min and each fine-tuning run 20–45 min on 2 CPU cores.

## Revision experiments (response to reviewer)

| Step | Command | Paper |
|---|---|---|
| Naive-label classifier, same protocol as Eq. (1) row | `python benchmark/train_naive.py` | Table 8 |
| Domain-gap statistics | `python detector/domain_gap.py` | Table 5 |
| Paired bootstrap + threshold transfer | `python detector/rev_analysis.py` | Tables 10, 14 |
| Wide-conductor generator (500 steps from pre_dr) | `INIT=$OPEN_DEFECT_ROOT/real/runs/pre_dr.pt python detector/train_hm.py pre wide 500 pre_wide` | Table 17 |
| Control (500 steps, unchanged generator) | `INIT=$OPEN_DEFECT_ROOT/real/runs/pre_dr.pt python detector/train_hm.py pre dr 500 pre_dr_cont` | Table 17 |
| Fine-tuning with half of each batch synthetic | `MIX=0.5 python detector/train_hm.py ft 1000 $OPEN_DEFECT_ROOT/real/runs/pre_dr.pt 800 ft_dr_1000_mix` | Table 17 |
| Evaluate revision models | `python detector/eval_new.py pre_wide pre_dr_cont ft_dr_1000_mix` | Table 17 |

`results/revision/` holds their logs, JSON results and weights.

## Standard detectors (Section 4.12, Table 18, Fig. 8)

YOLOv8n (Ultralytics), Faster R-CNN with a ResNet-18 FPN (torchvision) and CenterNet with a ResNet-18, trained from random
weights under exactly the U-Net protocol (same generator, same DeepPCB subsets, crops, augmentation, steps and schedule).
Needs `pip install torchvision ultralytics` (tested: torch 2.16.0, torchvision 0.29.2, ultralytics 8.4.232).

| Step | Command | Paper |
|---|---|---|
| All 25 runs, one after another (about 9 h on 2 CPU cores) | `bash detector/queue_baselines.sh` | Table 18 |
| One run, e.g. YOLOv8n on 50 real images after synthetic pre-training | `python detector/baselines.py yolo ft 50 b_yolo_pre 800 b_yolo_ft_50` | Table 18 |
| Metrics, paired bootstraps, CSV | `python detector/baseline_eval.py` | Table 18, Fig. 8, Section 4.12 |

`results/baselines/` holds the JSON and CSV results and the training log. Run one job at a time: two jobs on two
cores slow each other many-fold.

## Official DeepPCB metric and design-aware detector (Sections 4.12-4.13, Tables 19-20, Fig. 9)

| Step | Command | Paper |
|---|---|---|
| Official DeepPCB box metric (IoU > 0.33, open class), Python 3 port of evaluation/script.py | `python detector/official_eval.py pre_dr b_yolo_pre ...` | Tables 19, 20 |
| Design-aware U-Net (test image + template) and the extra Faster R-CNN subsets (about 10 h on 2 cores) | `bash detector/queue_round3.sh` | Tables 18, 20 |
| Design-aware evaluation and paired bootstraps | `python detector/da_eval.py` | Table 20 |

`detector/synth_pair.py` makes the synthetic (test image, template) pairs. `results/round3/` holds the JSON results and logs.
