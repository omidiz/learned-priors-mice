# Step 2: Open databases for computational neuroscience

> "Access" column:
> ✅ fully open (no registration, or simple registration only)
> 📝 registration and a data use agreement (DUA) required
> 🔒 formal application or institutional affiliation required
>
> "Laptop" column:
> 🟢 comfortable on a laptop
> 🟡 with selective download or streaming
> 🔴 needs substantial computing resources

---

## 1. Main repositories and portals

| Repository | Content | Format | Access |
|---|---|---|---|
| **DANDI Archive** (dandiarchive.org) | Largest repository of electrophysiology and calcium imaging; hundreds of datasets (mouse, monkey, human) | NWB | ✅ |
| **OpenNeuro** (openneuro.org) | Over a thousand human datasets: fMRI, EEG, MEG, iEEG | BIDS | ✅ |
| **CRCNS** (crcns.org) | Classic datasets: hippocampus (hc-*), visual cortex (pvc-*), motor cortex | various | 📝 |
| **Allen Brain Map** (portal.brain-map.org) | All Allen Institute data | NWB / AllenSDK | ✅ |
| **EBRAINS** (ebrains.eu) | Human Brain Project data, models and atlases | various | 📝 |
| **Buzsáki Lab Databank** | Long hippocampal and cortical recordings in rats and mice | various | ✅ |
| **PhysioNet** (physionet.org) | Clinical EEG, sleep, epilepsy | EDF | ✅ / 📝 |
| **NSRR** (sleepdata.org) | Large-scale polysomnography (thousands of people) | EDF | 📝 |
| **NeuroVault** | fMRI statistical maps | NIfTI | ✅ |
| **BossDB** | Large electron microscopy and connectomics data | volumetric | ✅ |
| **ModelDB / Open Source Brain** | Code of published models (NEURON, NEST, Brian) | code | ✅ |
| **Zenodo / Figshare / OSF** | Supplementary data of papers | various | ✅ |

---

## 2. Rodent electrophysiology and calcium imaging

| Dataset | Description | Access | Laptop |
|---|---|---|---|
| **Allen Visual Coding – Neuropixels** (2019) | ~58 sessions; 6 visual areas plus thalamus and hippocampus; **LFP**; PV/SST/VIP optotagging; running and pupil | ✅ | 🟡 |
| **Allen Visual Behavior – Neuropixels** (2022) | ~150 sessions; image change detection task; SST/VIP optotagging; LFP | ✅ | 🟡 |
| **Allen Visual Coding – 2-Photon** | ~60,000 neurons; several Cre lines; multiple layers | ✅ | 🟢 |
| **Allen Visual Behavior – 2-Photon** | **Same cells tracked over days**; familiar and novel images; SST/VIP/Exc | ✅ | 🟢 |
| **Allen OpenScope** | Community-proposed experiments (prediction, attention, illusions, etc.) | ✅ | 🟡 |
| **IBL Brain-Wide Map** (Nature 2025) | ~620,000 neurons, 699 probes, 139 mice, 12 labs; standardised decision task; all brain regions | ✅ (ONE API) | 🟡 |
| **Steinmetz et al. 2019** | ~30,000 neurons in 42 areas; visual choice task; condensed version in Neuromatch Academy | ✅ | 🟢 |
| **Stringer et al. 2019** | ~10,000 simultaneous neurons (2P); spontaneous activity and facial behaviour | ✅ (Figshare) | 🟢 |
| **Mesoscale Activity Map** (Svoboda/Chen 2024) | Multi-area Neuropixels in a motor working-memory task | ✅ (DANDI) | 🟡 |
| **CRCNS hc-3, hc-11, hc-18** | Rat hippocampus; place cells; ripples; sleep | 📝 | 🟢 |
| **DANDI 001701** (2026) | Neuropixels in entorhinal cortex and hippocampus during spatial task learning | ✅ | 🟡 |

## 3. Non-human primates

| Dataset | Description | Access |
|---|---|---|
| **Neural Latents Benchmark** (MC_Maze, MC_RTT, Area2_Bump, DMFC_RSG) | Motor and parietal cortex; benchmark for dynamical models | ✅ (DANDI) |
| **TVSD – THINGS Ventral Stream Spiking** | Array recordings from V1, V4 and IT to ~22,000 images | ✅ |
| **Brain-Score** | Ventral-stream data for comparison with deep networks | ✅ |
| **CRCNS pvc-*, dream** | Monkey V1 and motor cortex | 📝 |

## 4. Humans

| Dataset | Description | Access | Laptop |
|---|---|---|---|
| **Natural Scenes Dataset (NSD)** | 7T fMRI; 8 people; ~70,000 natural images | 📝 | 🟡 |
| **THINGS-data** | fMRI, MEG and EEG to thousands of object images | ✅ | 🟡 |
| **Human Connectome Project (HCP)** | Resting and task fMRI, dMRI and MEG; ~1,200 people | 📝 | 🔴/🟡 |
| **MPI-LEMON** | Resting EEG and MRI; ~220 young and older adults | ✅ | 🟢 |
| **Healthy Brain Network (HBN)** | EEG and MRI; thousands of children (ADHD, autism, etc.) | 📝 | 🟡 |
| **MNI Open iEEG Atlas** | "Normal" iEEG from ~100 patients, wake and sleep | ✅ | 🟢 |
| **Human single neurons** (Rutishauser and others, DANDI) | Hippocampal and amygdala neurons in memory tasks | ✅ | 🟢 |
| **TUH EEG Corpus** | Largest clinical EEG corpus (epilepsy) | 📝 | 🟡 |
| **CHB-MIT, Sleep-EDF** (PhysioNet) | Paediatric seizures; sleep stages | ✅ | 🟢 |
| **Cam-CAN** | MEG and MRI across the lifespan (18–88 years) | 🔒 | 🟡 |
| **UK Biobank / ABCD** | Tens of thousands of people | 🔒 (not suited to home work) | 🔴 |
| **MOABB** | EEG datasets for brain–computer interfaces | ✅ | 🟢 |

## 5. Anatomy, connectomes and transcriptomics

| Dataset | Description | Access |
|---|---|---|
| **MICrONS** | 1 mm³ of mouse visual cortex; all synapses plus function of the same neurons (CAVEclient) | ✅ |
| **FlyWire** (Nature 2024) | Complete fruit-fly brain connectome (~140,000 neurons) | ✅ |
| **Hemibrain / MANC** (Janelia) | Fly hemibrain and nerve-cord connectomes | ✅ |
| **H01** (Google) | 1 mm³ of human cortex | ✅ |
| **Allen Mouse Connectivity Atlas** | Mesoscale inter-areal connectivity | ✅ |
| **Allen Cell Types Database** | Patch-clamp, morphology and **ready GLIF and biophysical models** | ✅ |
| **Allen Brain Cell Atlas (ABC)** | Whole mouse brain single-cell atlas (MERFISH and scRNA-seq) | ✅ |
| **NeuroMorpho.Org** | Over 200,000 neuron morphologies | ✅ |
| **C. elegans** (WormWiring and Atanas 2023 data) | Connectome and whole-brain activity of the worm | ✅ |
| **Zebrafish whole-brain** (Ahrens lab) | Whole-brain calcium imaging in larval zebrafish | ✅ |

## 6. Ready-made simulation models

| Source | Description |
|---|---|
| **Allen V1 model** (Billeh et al. 2020) | ~50,000-neuron mouse V1 model with 17 cell types (BMTK) |
| **Blue Brain / EBRAINS models** | Biophysical cortical microcircuit |
| **The Virtual Brain (TVB)** | Whole-brain simulation with the human connectome |
| **ModelDB** | Over 1,800 published models |

---

## Software tools (all free, Python)

| Tool | Use |
|---|---|
| `allensdk`, `ONE-api` (IBL), `dandi`, `pynwb` | Data access and loading |
| `CAVEclient` | MICrONS access |
| `MNE-Python`, `specparam` (FOOOF) | EEG, MEG and LFP analysis |
| `nilearn`, `fMRIPrep` | fMRI analysis |
| `Brian2`, `NEST`, `NEURON` | Network simulation |
| `scikit-learn`, `PyTorch` | Machine learning and decoding |

---

## Summary for home-based work

Best combinations of rich data, open access and manageable size:

1. **Allen Brain Observatory** (Neuropixels and 2P): excellent documentation, cell types and behaviour
2. **IBL Brain-Wide Map**: the largest and most recent brain-wide data
3. **MICrONS**: structure and function together
4. **OpenNeuro + MNE**: for human data (EEG or iEEG)
5. **Neural Latents Benchmark**: for dynamical modelling or machine learning

## References
- IBL Brain-wide map (Nature 2025): https://pubmed.ncbi.nlm.nih.gov/40903598/
- Allen Visual Behavior Neuropixels release: https://alleninstitute.org/news/from-300000-mouse-neurons-scientists-hope-to-glean-how-the-brain-drives-behavior
- DANDI 001701: https://dandiarchive.org/dandiset/001701
