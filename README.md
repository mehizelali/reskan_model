# ResKAN: Scalable Kolmogorov–Arnold Networks for Deep Image Recognition

This repository contains the implementation of **ResKAN**, the model proposed in the thesis *"ResKAN: Scalable Kolmogorov–Arnold Networks for Deep Image Recognition"*.  
The framework replaces the channel-mixing MLP blocks of ResMLP with **Kolmogorov–Arnold Networks (KANs)**, leveraging **parametric Cauchy functions** as learnable basis functions to improve representational power.

<p align="center">
  <img src="https://github.com/mehizelali/reskan_model/blob/main/reskan.png" alt="ResKAN Architecture" width="600"/>
</p>

## Citation

If you use ResKAN in your research, please cite:

> Mehizel, A. (2025). *ResKAN: Scalable Kolmogorov-Arnold Networks
> for Deep Image Recognition*. Master's thesis, National Higher
> School of Statistics and Applied Economics (ENSSEA).
> https://doi.org/10.13140/RG.2.2.31745.72809

```bibtex
@thesis{mehizel2025reskan,
  author      = {Mehizel, Ali},
  title       = {ResKAN: Scalable Kolmogorov-Arnold Networks for Deep Image Recognition},
  year        = {2025},
  month       = sep,
  school      = {National Higher School of Statistics and Applied Economics},
  type        = {Master's thesis},
  doi         = {10.13140/RG.2.2.31745.72809},
  url         = {https://doi.org/10.13140/RG.2.2.31745.72809},
  advisor     = {Asri, Ayoub}
}
