# Acknowledgements & First-Finder Citations

`atlas-diffusers` is built from zero following the **Thank -> Break -> Remake -> Cite First Finder** engineering principle: thank the open-source ecosystem that made these models accessible, isolate the irreducible mathematical primitives, remake a minimal zero-pickle substrate with verified differential parity, and credit the earliest originators of every method.

## Upstream Open-Source Ecosystem

- **Hugging Face `diffusers` (v0.39.0.dev0 baseline)**: Warm thanks to the Hugging Face `diffusers` maintainers and contributors for establishing the open-source `config.json` + `safetensors` weight format, reference scheduler conventions, and community interoperability that `atlas-diffusers` targets directly as its differential parity oracle.
- **Hugging Face `safetensors`**: Zero-copy, pickle-free tensor serialization format used exclusively for all weight loading in `atlas-diffusers`.
- **PyTorch**: Native `scaled_dot_product_attention` (SDPA) and tensor execution runtime.

## Earliest Paper First-Finders

Every architectural block and solver primitive in `atlas-diffusers` traces to foundational published work:

1. **Diffusion Probabilistic Models**: Jascha Sohl-Dickstein, Eric A. Weiss, Niru Maheswaranathan, and Surya Ganguli (2015), *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*, ICML 2015.
2. **Denoising Diffusion Probabilistic Models (DDPM)**: Jonathan Ho, Ajay Jain, and Pieter Abbeel (2020), *Denoising Diffusion Probabilistic Models*, NeurIPS 2020.
3. **Denoising Diffusion Implicit Models (DDIM)**: Jiaming Song, Chenlin Meng, and Stefano Ermon (2020), *Denoising Diffusion Implicit Models*, ICLR 2021.
4. **Elucidating the Design Space of Diffusion-Based Generative Models (EDM / Euler Discrete)**: Tero Karras, Miika Aittala, Timo Aila, and Samuli Laine (2022), *Elucidating the Design Space of Diffusion-Based Generative Models*, NeurIPS 2022.
5. **DPM-Solver & DPM-Solver++**: Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, and Jun Zhu (2022), *DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps*, NeurIPS 2022; and *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models* (2022).
6. **Flow Matching**: Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le (2022), *Flow Matching for Generative Modeling*, ICLR 2023.
7. **Variational Autoencoders (VAE)**: Diederik P. Kingma and Max Welling (2013), *Auto-Encoding Variational Bayes*, ICLR 2014.
8. **Latent Diffusion Models (LDM / Stable Diffusion)**: Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer (2022), *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022.
9. **SDXL**: Dustin Podell, Zion English, Kyle Lacey, Andreas Blattmann, Tim Dockhorn, Jonas Müller, Joe Penna, and Robin Rombach (2023), *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis*, ICLR 2024.
10. **Diffusion Transformers (DiT)**: William Peebles and Saining Xie (2022), *Scalable Diffusion Models with Transformers*, ICCV 2023.
11. **Scaling Rectified Flow Transformers (SD3 / MMDiT)**: Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim Dockhorn, Zion English, Kyle Lacey, Alex Goodwin, Yannik Marek, and Robin Rombach (2024), *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*, ICML 2024.
12. **Flux (Rectified Flow Dual/Single-Stream MMDiT with Axial RoPE)**: Black Forest Labs (2024), *FLUX.1 Technical Architecture & Open Weights*.
13. **Wan (Video Diffusion Transformer, roadmap reference)**: Wan Team, Alibaba (2025), *Wan: Open and Advanced Large-Scale Video Generative Models*.
14. **Rotary Position Embeddings (RoPE)**: Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*.
15. **Plato's Key (upstream residual/representation method cited in Atlas seam compatibility)**: Stanford Hazy Research.
16. **2-Bit Saturating Hysteresis Counters**: James E. Smith (1981), *A Study of Branch Prediction Strategies*, ISCA 1981.
17. **Four-Valued Epistemic Logic**: Nuel D. Belnap Jr. (1977), *A Useful Four-Valued Logic*, in *Modern Uses of Multiple-Valued Logic*, Reidel.
18. **Dependency-Directed Backtracking & Nogoods**: Richard M. Stallman and Gerald Jay Sussman (1977), *Forward Reasoning and Dependency-Directed Backtracking in a System for Computer-Aided Circuit Analysis*, Artificial Intelligence 9(2).
19. **Multistep Linear Extrapolation (Adams-Bashforth)**: Francis Bashforth and John Couch Adams (1883), *An Attempt to Test the Theories of Capillary Action*, Cambridge University Press.
20. **Predictor-Corrector ODE Integration**: Karl Heun (1900), *Neue Methoden zur approximativen Integration der Differentialgleichungen einer unabhängigen Veränderlichen*, Zeitschrift für Mathematik und Physik 45.
21. **DeepCache (Training-Free Diffusion Feature Caching)**: Xinyin Ma, Gongfan Fang, and Xinchao Wang (2024), *DeepCache: Accelerating Diffusion Models for Free*, CVPR 2024.
22. **TeaCache (Timestep Embedding-Aware Diffusion Caching)**: Feng Liu, Shiwei Zhang, Xiaofeng Wang, Yujie Wei, Haonan Qiu, Yuzhong Zhao, Yingya Zhang, Qixiang Ye, and Fang Wan (2024), *Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model* (TeaCache).
23. **TaylorSeer (Feature Forecasting for Diffusion Acceleration)**: Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, and Linfeng Zhang (2025), *From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers* (TaylorSeer).
