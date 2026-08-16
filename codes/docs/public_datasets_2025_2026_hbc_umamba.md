# Public datasets for HBC-Net on existing U-Mamba

| Priority | Dataset | Modality | Task/Labels | Why for HBC-Net | Download/Access | Suggested stage | Source URL |
|---|---|---|---|---|---|---|---|
| 1 | MSD Task03 Liver | CT | Liver + liver tumor | Simplest organ→lesion tree: foreground→liver→tumor; ideal first sanity check | AWS Open Data / MSD tar | Stage 4 first real run | https://registry.opendata.aws/msd/ |
| 1 | LiTS | CT | Liver + liver tumor | Classic liver/tumor benchmark; useful external validation after MSD | Challenge/official archives | Stage 5 | https://competitions.codalab.org/competitions/17094 |
| 2 | AMOS22 | CT + MRI | 15 abdominal organs | Supports multi-organ and CT/MRI universal claim | Grand Challenge / Zenodo | Stage 5-6 | https://amos22.grand-challenge.org/ |
| 2 | BraTS 2024/2025 | MRI | Whole tumor / core / enhancing / edema | Tumor-region hierarchy and MRI modality stress test | Synapse / challenge portal | Stage 6 | https://www.synapse.org/brats2024 |
| 2 | KiTS23 | CT | Kidney / tumor / cyst | Organ→lesion and sibling tumor/cyst hierarchy | Grand Challenge | Stage 6 | https://kits-challenge.org/kits23/ |
| 2 | WORD | CT | 16 abdominal organs | Multi-organ expansion with medium label count | Official project/GitHub | Stage 6 | https://github.com/HiLab-git/WORD |
| 3 | TotalSegmentator CT | CT | 104/117 whole-body structures | Large-label stress test for label tree and binary codebook scalability | Zenodo / GitHub | Stage 7 | https://github.com/wasserth/TotalSegmentator |
| 3 | TotalSegmentator MRI | MRI | 59 MR anatomical structures | MRI large-label stress test; supports modality generality | Zenodo / GitHub | Stage 7 | https://github.com/wasserth/TotalSegmentator |
| 3 | AbdomenAtlas | CT | Large-scale abdomen multi-organ | Scale-up training/validation for strong encoder experiments | GitHub / dataset portal | Stage 7 | https://github.com/MrGiovanni/AbdomenAtlas |
| 3 | FLARE 2025 | CT/MRI depending task | Pan-cancer / abdominal segmentation | Recent challenge relevance and pan-cancer setting | Challenge portal | Stage 8 | https://flare22.grand-challenge.org/ |
| Reference | SA-Med2D-20M | 2D multi-modal | 4.6M images, 19.7M masks | Foundation/universal background; not first 3D HBC dataset | OpenMedLab dataset page | Related work / optional pretraining | https://github.com/openmedlab/dataset/blob/main/SA-Med2D-20M.md |
| Reference | IMed-361M | 2D interactive multi-modal | 6.4M images, 87.6M GT masks, 204 targets | Used by SyncSAM; important universal segmentation reference | IMIS benchmark | Related work | https://uni-medical.github.io/IMIS-Benchmark/ |
| Reference | MedSAM2 dataset collection | 3D + video, multi-modal | 455k 3D image-mask pairs + video frames reported | Promptable 3D/video foundation reference; not necessarily a simple direct download | Project/GitHub | Related work | https://medsam2.github.io/ |
| Reference | UniverSeg / MegaMedical | 2D multi-task | Many public medical segmentation datasets | Unseen-task universal segmentation boundary; not HBC-style label tree | Project page | Related work | https://universeg.csail.mit.edu/ |
