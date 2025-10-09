# Assignment 4: GAN Variants on Pokémon Dataset

## Dataset

We will use the Pokémon dataset:
 👉 https://www.kaggle.com/datasets/kvpratama/pokemon-images-dataset

- Use **700 images for training** and **100 images for testing**.
- All images must be resized to **64×64**.
- Normalize to the range **[-1, 1]** (`transforms.Normalize([0.5]*3, [0.5]*3)`).

------

## Tasks

You will implement **four GAN models** step by step:

### Q1. DCGAN

- Given a **basic DCGAN generator and discriminator**.
- Train on the Pokémon dataset.
- Save and visualize generated images after each epoch (5×5 grid).

### Q2. DCGAN + DiffAug

- Use **DiffAugment** (policies: `color,translation`) to apply augmentation **inside the discriminator**.
- Import `DiffAugment` from the provided `diff_aug.py` file.
- Compare generated results with Q1.

### Q3. Conditional DCGAN

- Since the Pokémon dataset has no labels, use **PCA + KMeans** to assign pseudo-labels.
  - Extract PCA features (≈50 dimensions).
  - Run **KMeans with K=5** clusters.
  - Assign each Pokémon to one of 5 pseudo-classes.
- Given DCGAN to be **conditional**:
  - Generator takes `(z, label)`.
  - Discriminator takes `(image, label)`.
- Train and visualize generated Pokémon for each class.

### Q4. Conditional DCGAN + DiffAug

- Combine Q2 and Q3:
  - Conditional DCGAN with **DiffAugment in discriminator**.
- Compare with Q1–Q3 in terms of sample quality and diversity.

------

## Implementation Details

- **Losses:** Use **hinge loss** (functions provided in starter code).
- **Optimizer:** Adam with `lr=2e-4, betas=(0.5,0.999)`.
- **Batch size:** 32.
- **Epochs:** 30–50.
- **Noise vector size:** 100.
- **Generator final activation:** `tanh`.
- **Discriminator final activation:** none (raw scalar output).

------

## Deliverables

1. Generated image grids (`.png`) at the end of each epoch.

2. A **short report** (≤1 page) comparing results across Q1–Q4.

- How does DiffAug affect performance?
- Does conditional training improve quality?
- Which combination works best on this small dataset?

------

## Tips for Success

- Always normalize dataset to **[-1, 1]**.
- Use `nn.LeakyReLU(0.2)` in discriminator, `nn.ReLU()` in generator.
- Save image grids with `torchvision.utils.save_image(..., normalize=True, value_range=(-1,1))`.
- Debug with **few epochs** first to check if models are learning.
- Keep a fixed noise vector (and fixed labels for conditional GAN) to visualize progression.

------

## Submission Checklist

✅ Q1–Q4 code filled in (no TODOs remaining).
 ✅ PNG grids for each experiment.
 ✅ Report with observations.

Good luck, and have fun generating Pokémon! ✨