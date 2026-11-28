# Put the MADBase files here

Pick ONE source (same data in all three):

1. HuggingFace (easiest, no account): https://huggingface.co/datasets/MagedSaeed/MADBase
   -> "Files and versions" -> download the train and test parquet files into this folder.
   Or in Python:  `from datasets import load_dataset; ds = load_dataset("MagedSaeed/MADBase")`
2. Kaggle (needs account + kaggle.json): https://www.kaggle.com/mloey1/ahdd1
   -> csvTrainImages / csvTrainLabel / csvTestImages / csvTestLabel into this folder.
   Check the orientation after reshape(28, 28); use .T if the digits look rotated.
3. Official (AUC): https://datacenter.aucegypt.edu/shazeem  -> MAHDBase_TrainingSet.rar / MAHDBase_TestingSet.rar

Then run:  python scripts/prepare_external.py
