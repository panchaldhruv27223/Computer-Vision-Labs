# Assignment 3: Autoencoders & Variational Autoencoders with Pokémon Dataset

## 📊 Dataset
We use the Pokémon dataset (~800–900 images):

👉 [Download here](https://www.kaggle.com/datasets/kvpratama/pokemon-images-dataset)

# 📝 Instructions

- Use Google colab and upload the dataset on google drive or you can find a method to connect with kaggle dataset.
- Split dataset: **800 images for training, 100 for testing**.  
- Resize all images to **128x128**.  
- Implement the three models step by step.  
- Use **MSE Loss** for reconstruction (for Autoencoders).  
- For **VAE**, add the **KL divergence loss** term.  

---

## 📌 Tasks

### Q1: MLP Autoencoder
- Implement encoder and decoder using **linear layers**.  
- Train and visualize reconstructions.  

---

### Q2: CNN Autoencoder
- Use **Conv2D layers** in encoder and **ConvTranspose2D** in decoder.  
- Train and visualize reconstructions.  

**Latent Interpolation:**
1. Encode two test images.  
2. Linearly interpolate between latent vectors.  
3. Decode interpolations back into images.  
4. Visualize as a sequence:  Image1 → Interpolations → Image2


---

### Q3: Variational Autoencoder (VAE)
- Implement encoder that outputs **μ (mean)** and **σ (variance)**.  
- Use **reparameterization trick** to sample latent vector.  
- Add **KL divergence loss**.  
- Train and visualize reconstructions.  
- Perform **latent interpolation** as in Q2, but with **VAE latent space**.  
- Sample **random latent vectors** and decode them into **new Pokémon images**.  

---

### Q4: Generative Exploration
- Compare **Autoencoder vs VAE**:  
- Which one can generate new samples?  
- Why?  

---

## 📊 Deliverables
- Your code implementation (`assignment_question.ipynb`).  
- Plots of reconstruction results.  
- Latent interpolation visualization.  
- Randomly generated VAE samples.  
- Short answers for conceptual questions.  

---

## 💡 Hints
- Use **Adam optimizer** with learning rate `1e-3`.  
- Train for ~20 epochs (adjust if needed).  
- Use **matplotlib** for visualization.  
- Keep latent space size around **64–128**.  

---

## References

- Assignment drafted with help of GPT.
