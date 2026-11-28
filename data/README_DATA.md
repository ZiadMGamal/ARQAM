# Data Card - ARQAM  (owner: M2)

## Sources
| Source | Train | Test | Notes |
|---|---|---|---|
| MADBase (El-Sherif & Abdelazeem, 2007) | 60,000 | 10,000 | 28x28, 700 writers |
| Collected sheets W01-W10 | TODO | - | train / val only |
| Collected sheets W11-W15 | - | TODO | test only (unseen writers) |
| GLUT pad digits | TODO | - | extra variety (M5) |

## Conventions
- Folder name "0".."9"  <->  digit ٠..٩
- After thresholding: white ink (255) on black background (0)
- Every image goes through `arqam.preprocessing.normalize_digit`

## Split rules
- MADBase train -> 85% train / 15% val (stratified, random_state=42)
- No writer appears in both train and test
- Full list: `splits_manifest.csv` (path, label, source, writer, split)

## Images per class (fill after QA)
| ٠ | ١ | ٢ | ٣ | ٤ | ٥ | ٦ | ٧ | ٨ | ٩ |
|---|---|---|---|---|---|---|---|---|---|
|   |   |   |   |   |   |   |   |   |   |
